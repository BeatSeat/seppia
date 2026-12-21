import Front.Prog

open Lachesis.Front

structure BlockMma where
  acc : List String
  lhs : List String
  rhs : List String
  scales : String × String
  deriving Repr

def mmaOp := "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3"

def operand (regs : List (String × String)) (ty : String) (o : Opd) : Except String String := do
  let .word s := o | throw "expected register"
  unless regs.lookup s == some ty do throw s!"{s} should be {ty}"
  return s

def fragment (regs : List (String × String)) (ty : String) (n : Nat) (o : Opd) : Except String (List String) := do
  let .vec elems := o | throw "expected fragment"
  unless elems.length == n do throw "invalid fragment size"
  elems.mapM (operand regs ty)

def decodeAtom (regs : List (String × String)) (s : Stmt) : Except String BlockMma := do
  unless s.guard.isNone && ".".intercalate s.op == mmaOp do throw "unexpected MMA instruction"
  let [d,a,b,c,sa,.vec [.word "0",.word "0"],sb,.vec [.word "0",.word "0"]] := s.opds
    | throw "unexpected scale selectors"
  let acc ← fragment regs "f32" 4 d
  let initial ← fragment regs "f32" 4 c
  unless acc == initial && acc.eraseDups.length == 4 do throw "invalid in-place accumulator"
  return {acc, lhs := ← fragment regs "b32" 4 a, rhs := ← fragment regs "b32" 2 b,
          scales := (← operand regs "b32" sa, ← operand regs "b32" sb)}

def scanOp (regs : List (String × String)) (s : Stmt) : Except String (String × String) := do
  unless s.guard.isNone do throw "unexpected guarded shuffle"
  let [.pipe dst pred, src, .word displacement, .word "0", .word mask] := s.opds
     | throw "unexpected shuffle operands"
  let _ ← operand regs "b32" dst
  let _ ← operand regs "pred" pred
  let _ ← operand regs "b32" src
  return (displacement,mask)

open Lachesis

def supplementalSparse (s : Stmt) (constants : List String) : Bool :=
  let op := ".".intercalate s.op
  op == "match.any.sync.b32" || op == "ld.const.u16" ||
    (op == "mov.u64" && (Opd.wordsList s.opds).any constants.contains)

def sparseCheck (ss : List Stmt) (regs : List (String × String)) (cs : List Decl)
    (extra : Nat) : Except String String := do
  let op : Stmt → String := fun st => ".".intercalate st.op
  let mut consts := []
  for d in cs do
    let [i] := d.items | throw "unexpected constant count"
    let .array values := i.init | throw "constant table initializer missing"
    unless i.name.endsWith "k_cptc10_tab64_f16_cE" && d.ty == "b8" && d.align == some 2 &&
      i.dims == [some 128] && values.length == 126 && values.all (fun v => 0 ≤ v && v < 256) do
      throw "invalid constant table"
    consts := i.name :: consts
  let mut countMatch := 0
  let mut countTrans := 0
  let mut countConst := 0
  let mut countLoad := 0
  for st in ss do
    let opcode := op st
    if supplementalSparse st consts || opcode == "movmatrix.sync.aligned.m8n8.trans.b16" then
      unless st.guard.isNone do throw "unexpected predicated instruction"
      match opcode, st.opds with
      | "match.any.sync.b32", [d,a,.word "-1"] =>
        let _ ← operand regs "b32" d
        let _ ← operand regs "b32" a
        countMatch := countMatch+1
      | "movmatrix.sync.aligned.m8n8.trans.b16", [d,a] =>
        let _ ← operand regs "b32" d
        let _ ← operand regs "b32" a
        countTrans := countTrans+1
      | "mov.u64", [d,.word a] =>
        let _ ← operand regs "b64" d
        unless consts.contains a do throw "unbound constant"
        countConst := countConst+1
      | "ld.const.u16", [d,.mem [a]] =>
        let _ ← operand regs "b16" d
        let _ ← operand regs "b64" a
        countLoad := countLoad+1
      | _, _ => throw s!"unexpected operands {opcode}"
  unless countMatch == 16 && countTrans == 2 && countConst == 2 * cs.length &&
    countLoad == countConst && extra == countLoad + countConst + 18 do throw "incomplete coverage"
  let count := fun opcode => (ss.filter fun st => op st == opcode).length
  unless count "atom.shared.or.b32" == 16 && count "atom.shared.cas.b32" == 32 &&
    count "bar.warp.sync" == 19 && count "bar.sync" == 8 do throw "grouping markers"
  let scans ← (ss.filter (fun s => op s == "shfl.sync.up.b32")).mapM (scanOp regs)
  unless scans == ["1","2","4","8","16"].map (fun k => (k,"-1")) do throw "bad scan offsets"
  return s!"{countMatch} full warp matches, {countTrans} transposes, {countLoad} constant loads, grouping and prefix markers"

def statements (constants : List String) (body : List BItem) (V : Vars) (frames₀ : List Frame)
    (n : Nat) (vars : List String) (sreg : String → Option Nat) : DM (Nat × Nat) := do
  let mut frames := frames₀
  let mut remaining := vars
  let mut nextId := n
  let mut native := 0
  let mut extra := 0
  let labels := body.filterMap fun | .label l => some l | _ => none
  unless labels.eraseDups.length == labels.length do throw "duplicate label"
  for item in body do
    match item with
    | .open => frames := [] :: frames
    | .close =>
      unless frames.length > frames₀.length do throw "scope underflow"
      frames := frames.drop 1
    | .decl d =>
      let binds : Frame ← if d.space == "reg" then do
          let rs ← regNamesOf d nextId
          nextId := nextId + rs.length
          pure rs
        else if d.space == "param" then frameVars d
        else do
          let here := remaining.take d.items.length
          remaining := remaining.drop d.items.length
          pure ((d.items.zip here).filterMap fun (i, name) =>
            (V.vars.find? (·.name == name)).map fun v => (i.name, .var v))
      let frame := binds ++ frames.headD []
      Frame.once frame
      frames := frame :: frames.drop 1
    | .label _ => pure ()
    | .targets .. => throw "unexpected branch table"
    | .stmt st =>
      let scopes := frames
      let E : Names := { name := fun s => scopes.findSome? (Frame.named · s), sreg }
      let op := ".".intercalate st.op
      let masked := op == "shfl.sync.up.b32" && (Opd.wordsList st.opds).getLast? == some "15"
      if op == mmaOp || op == "movmatrix.sync.aligned.m8n8.trans.b16" || masked || supplementalSparse st constants then
        for word in Opd.wordsList st.opds do
          if word.startsWith "%" then
            let some (.reg _ _) := E.name word | throw s!"unbound extension operand {word}"
        extra := extra + 1
      else
        let (_, out, _) ← readStmt table E st
        match out with
        | .bra l => unless labels.contains l do throw s!"unknown branch target {l}"
        | .brx .. => throw "unexpected indexed branch"
        | _ => pure ()
        native := native + 1
  unless frames.length == frames₀.length && remaining.isEmpty do throw "unbalanced body"
  return (native,extra)

def coverage (tops : List Top) : Except String (Nat × Nat) := do
  let [(entry,ps,dirs,body)] := tops.filterMap fun | .entry e p d b => some (e,p,d,b) | _ => none
    | throw "expected one entry"
  unless tops.filterMap (fun | .addressSize n => some n | _ => none) == [64] do throw "unexpected address size"
  PTX.checkEntryDirectives dirs
  let declarations := tops.filterMap fun | .decl d => some d | _ => none
  let ds := declarations.filter (·.space != "const")
  let constants := (declarations.filter (·.space == "const")).flatMap (fun d => d.items.map (·.name))
  let (texts,decls) ← varsOf (ds ++ ps ++ bodyVars body)
  let names := apart texts
  let named ← namedOf texts decls [entry] body
  let layout ← PTX.buildLayout (decls.drop ds.length ++ decls.take ds.length) named
  let V ← Vars.of names layout
  let used := launchedUsedOf body
  let init : DState := { regs := (List.range used.length).map some }
  let nm := (ds.map (·.items.length)).sum
  let frames := [[], frameOf V texts names (List.range' nm ps.length), frameOf V texts names (List.range nm)]
  (statements constants body V frames used.length (names.toList.drop (nm + ps.length))
    (fun s => used.findIdx? (fun r => r.print == s))).run' init


def checkPtx (text : String) : Except String String := do
  let some (.word ".version" :: .word _ :: .word ".target" :: ts) := lex text | throw "bad header"
  let some (.word "sm_120a" :: _) := some ts | throw "expected sm_120a"
  let tops ← topsOf (← targetsOf ts)
  let (stock,ext) ← coverage tops
  let [body] := tops.filterMap fun | .entry _ _ _ body => some body | _ => none
    | throw "expected one entry"
  let regs := body.flatMap fun | .decl d => if d.space == "reg" then d.items.map (fun i => (i.name,d.ty)) else [] | _ => []
  let ss := body.filterMap fun | .stmt s => some s | _ => none
  unless stock + ext == ss.length do throw "statement coverage mismatch"
  let msg := s!"{ss.length} statements ({stock} Lachesis, {ext} supplementary)"
  let opcode : Stmt → String := fun s => ".".intercalate s.op
  if ss.any (fun st => st.op.head? == some "match") then
    let cs := tops.filterMap fun | .decl d => if d.space == "const" then some d else none | _ => none
    return msg ++ ", checked " ++ (← sparseCheck ss regs cs ext)
  let trans := ss.filter (fun s => s.op.head? == some "movmatrix")
  if !trans.isEmpty then
    unless ext == 2 && trans.length == 2 do throw "expected two transposed probability fragments"
    let mut prob := []
    for st in trans do
      unless st.guard.isNone && opcode st == "movmatrix.sync.aligned.m8n8.trans.b16" do
        throw "invalid attention fragment transpose"
      let [dst,src] := st.opds | throw "bad transpose arity"
      let _ ← operand regs "b32" src
      prob := prob ++ [← operand regs "b32" dst]
    let mmas := ss.filter (fun s => s.op.head? == some "mma")
    unless mmas.length == 20 do throw "expected four QK and sixteen PV MMA instructions"
    for (st, i) in mmas.zipIdx do
      unless opcode st == "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32" do
        throw "unexpected attention MMA"
      let [d,a,b,c] := st.opds | throw "bad attention MMA arity"
      let _ ← fragment regs "f32" 4 d
      let _ ← fragment regs "b32" 4 a
      let _ ← fragment regs "f32" 4 c
      let rhs ← fragment regs "b32" 2 b
      unless i < 4 || rhs == prob do throw "PV does not consume transposed fragments"
    return s!"{msg}, checked 2 transposes, 4 QK and 16 PV MMA operands"
  let scans ← (ss.filter (fun s => opcode s == "shfl.sync.up.b32")).mapM (scanOp regs)
  if !scans.isEmpty then
    let masks := [("1","-1"),("2","-1"),("4","-1"),("8","-1"),("16","-1"),("1","15"),("2","15")]
    unless ext == 4 && scans == masks.flatMap (fun m => [m,m]) do throw "incorrect worklist scan"
    return s!"{msg}, checked 10 full and 4 partial-mask shuffle operands"
  let atoms ← (ss.filter (fun s => s.op.head? == some "mma")).mapM (decodeAtom regs)
  unless ext == 6 && atoms.length == 6 && (atoms.map (·.acc)).eraseDups.length == 1 do
    throw "expected two sets of three residual MMAs with a common accumulator"
  for i in [0,3] do
    let group := (atoms.drop i).take 3
    unless (group.map (·.lhs)).eraseDups.length == 1 && (group.map (·.scales.1)).eraseDups.length == 1 &&
      (group.map (·.rhs)).eraseDups.length == 3 && (group.map (·.scales.2)).eraseDups.length == 3 do
      throw "invalid residual group"
  let marks := ss.filterMap fun st =>
    match opcode st with
    | "cp.async.commit_group" => some "commit"
    | "cp.async.wait_group" => some ("wait" ++ String.join (Opd.wordsList st.opds))
    | "bar.sync" => some ("sync" ++ String.join (Opd.wordsList st.opds))
    | "ldmatrix.sync.aligned.m8n8.x4.shared.b16" => some "A"
    | "ldmatrix.sync.aligned.m8n8.x2.shared.b16" => some "B"
    | op => if op == mmaOp then some "M" else none
  let tile := ["A", "B", "M", "B", "M", "B", "M"]
  unless marks == ["commit","commit","wait1","sync0","commit"] ++ tile ++ tile do
    throw s!"unexpected pipeline markers {marks}"
  return s!"{msg}, checked {atoms.length} block-scaled MMA operand sets and pipeline markers"

def rejectFault (ptx spec change : String) : IO Unit := do
  let bad := ptx.replace spec change
  unless bad != ptx do throw <| IO.userError "test mutation missed the target"
  match checkPtx bad with
  | .ok _ => throw <| IO.userError "an invalid instruction passed"
  | .error _ => pure ()

def main (files : List String) : IO Unit := do
  for path in files do
    let text ← IO.FS.readFile path
    match checkPtx text with
    | .ok s => IO.println s!"{path} Lachesis parsed {s}"
    | .error why => throw <| IO.userError why
    if text.contains "match.any.sync" then
      rejectFault text "match.any.sync.b32" "match.all.sync.b32"
    else if text.contains mmaOp then
      rejectFault text "{0,0}" "{1,0}"
      rejectFault text "cp.async.wait_group 1;" "cp.async.wait_group 2;"
    else if text.contains "movmatrix.sync.aligned" then
      rejectFault text "movmatrix.sync.aligned.m8n8.trans.b16" "movmatrix.sync.aligned.m8n8.trans.b32"
    else
      rejectFault text ", 0, 15;" ", 0, 7;"
    rejectFault text "ld.param.u64" "ld.param.u150"
    IO.println s!"{path} malformed PTX controls refused"
