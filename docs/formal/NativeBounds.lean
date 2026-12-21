import Std

namespace Nvfp4

theorem stage (step : Nat) :
    step % 3 ≠ (step + 2) % 3 ∧ (step+1) % 3 ≠ (step + 2) % 3 ∧
    (step + 3) % 3 = step % 3 := by omega

theorem slots (m : Nat) (h : m ≤ 32) :
    m * 8 ≤ 256 ∧ 3472*m + 512*2*(m*8) ≤ 2048*4*(m*8) ∧
    880*(m*8) ≤ 512*2*(m*8) := by omega

theorem weight (t w g k e : Nat) (ht : t < 32) (hw : w < 2) (hg : g < 8)
    (hk : k < 16) (he : e < 256) :
    let r := 16*t + w*8 + g
    r < 512 ∧ e*1024 + 2*r + 1 < 256*1024 ∧ e*1024 + r + 512 < 256*1024 ∧
      64*k+63 < 1024 ∧ 8*k+7 < 128 := by
  dsimp
  omega

theorem slotWrite (s t w g h : Nat) (hs : s < 256) (ht : t < 64) (hw : w < 2)
    (hg : g < 8) (hh : h < 2) :
    s*2048 + 32*t + 16*w + g + 8*h < 256*2048 := by omega

theorem unique (s t w g h s' t' w' g' h' : Nat) (ht : t < 64) (hw : w < 2)
    (hg : g < 8) (hh : h < 2) (ht' : t' < 64) (hw' : w' < 2)
    (hg' : g' < 8) (hh' : h' < 2)
    (same : s*2048 + 32*t + 16*w + g + 8*h = s'*2048 + 32*t' + 16*w' + g' + 8*h') :
    s = s' ∧ t = t' ∧ w = w' ∧ g = g' ∧ h = h' := by omega

theorem packed (i k t u : Nat) (hi : i < 128) (hk : k < 16) (ht : t < 3) (hu : u < 2) :
    t*256 + i*2 + u < 768 ∧ t*128 + i < 384 ∧ k*16+15 < 256 := by omega

theorem swizzle (r c : BitVec 32) (hr : r < 32) (hc : c < 4) :
    let p := (r <<< 6) + ((c ^^^ ((r >>> 1) &&& 3#32)) <<< 4)
    (p + 15 < 2048) ∧ (p &&& 15#32 = 0#32) ∧ p >>> 6 = r ∧
      (((p >>> 4) &&& 3#32) ^^^ ((r >>> 1) &&& 3#32)) = c := by bv_decide

theorem prefixLanes (tid : Nat) :
    (tid / 32 = 0 ∧ tid % 32 < 4) ↔ tid < 4 := by omega

theorem prefixSources (lane : Nat) (h : lane < 4) :
    (lane ≥ 1 → lane - 1 < 4) ∧ (lane ≥ 2 → lane - 2 < 4) := by omega

theorem prefixFour (a b c d : Nat) :
    let v0 := a
    let v1 := b + a
    let v2 := c + b
    let v3 := d + c
    v0 = a ∧ v1 = a+b ∧ v2+v0 = a+b+c ∧ v3+v1 = a+b+c+d := by
  dsimp
  omega

theorem chunk (start count nslots g : Nat) (hn : nslots ≤ 256) (hc : 0 < count)
    (hc8 : count ≤ 8) (endPos : start + count ≤ nslots) (hg : g < 8) :
    let p := start + min g (count - 1)
    start ≤ p ∧ p < start + count ∧ p < 256 ∧ (g < count → p = start + g) := by
  dsimp
  omega

theorem downAddress (tile warp g h expert k : Nat) (ht : tile < 64) (hw : warp < 2)
    (hg : g < 8) (hh : h < 2) (he : expert < 256) (hk : k < 4) :
    let row := 2048 * expert + 32 * tile + 16 * warp + 8 * h + g
    row * 256 + 64 * k + 63 < 256 * 2048 * 256 ∧
    row * 32 + 8 * k + 7 < 256 * 2048 * 32 := by
  dsimp
  omega

theorem prefetchData (r r' c c' : Nat) (hr : r < 16) (hr' : r' < 16)
    (hc : c < 4) (hc' : c' < 4) (t t' : Nat)
    (same : 4*(r + 16*t) + c = 4*(r' + 16*t') + c') :
    t = t' ∧ r = r' ∧ c = c' := by omega

theorem stageLayout : 32*64 + 32*8 + 3*8*64 + 3*8*8 ≤ 4096 ∧
    3*4096 = 12288 := by decide

theorem warpIndex (w : BitVec 32) (hw : w < 8) :
    w &&& 0#32 = (w % 2#32) % 1#32 ∧
    w &&& 1#32 = (w % 4#32) % 2#32 ∧
    w &&& 3#32 = (w % 8#32) % 4#32 := by bv_decide

theorem transposeIndex (lane elt : Nat) (hl : lane < 32) (he : elt < 2) :
    let col := (lane % 4)*2 + elt
    let row := lane / 4
    let newLane := col*4 + row / 2
    let newElt := row % 2
    newLane < 32 ∧ newElt < 2 ∧ (newLane % 4)*2 + newElt = row ∧
      newLane / 4 = col := by dsimp; omega

theorem warpWriters (tid : Nat) (ht : tid < 64) :
    let r := tid / 4
    let c := tid % 4
    let wr := (tid / 32)*16 + (r % 8)
    wr + 8 < 32 ∧ c < 4 ∧ r < 16 ∧ (r < 8 → r + 16 < 24) := by dsimp; omega

theorem sharedUnique (i j a b : Nat) (hi : i < 64) (hj : j < 64) (ha : a < 2) (hb : b < 2)
    (h : i / 32 * 16 + (i / 4) % 8 + a * 8 = j / 32 * 16 + (j / 4) % 8 + b * 8)
    (c : i % 4 = j % 4) : i = j ∧ a = b := by omega
theorem chunkSize (count idx : Nat) (h : idx < (count+7)/8) :
    let base := idx*8
    let n := min 8 (count - base)
    1 ≤ n ∧ n ≤ 8 ∧ base + n ≤ count ∧ (count+7)/8 ≤ count := by dsimp; omega

theorem chunkRoute (base count slotRank : Nat) (limit : base+count ≤ 256)
    (valid : slotRank < count) :
    let index := slotRank / 8
    let lane := slotRank % 8
    index < (count+7)/8 ∧ lane < min 8 (count-index*8) ∧
      base + index*8 + lane = base + slotRank ∧ base + slotRank < 256 := by dsimp; omega

theorem chunkNoOverlap (count i j p q : Nat)
    (hp : p < min 8 (count-8*i)) (hq : q < min 8 (count-8*j)) (h : i*8+p = j*8+q) :
    i=j ∧ p=q := by omega

theorem scaleAndRows (lane warp part : Nat) (hl : lane < 32) (hw : warp < 2) (hp : part < 2) :
    let group := lane / 4
    let src := (2*(lane % 4) + part)*4
    let wScale := warp*16 + group + (lane%2)*8
    let wCodes := warp*16 + lane%16
    src < 32 ∧ src/4 = 2*(lane%4)+part ∧ wScale < 32 ∧ wCodes < 32 ∧
    2 * part + lane / 16 < 4 ∧ 2 * part + (lane/8)%2 < 4 ∧
    wScale / 16 = warp ∧ wScale % 8 = group := by dsimp; omega

theorem singleWriterUp (s t w g s' t' w' g' : Nat)
    (t32 : t < 32) (w2 : w < 2) (g8 : g < 8) (t32' : t' < 32) (w2' : w' < 2) (g8' : g' < 8)
    (same : s*512 + 16*t + 8*w + g = s'*512 + 16*t' + 8*w' + g') :
    s=s' ∧ t=t' ∧ w=w' ∧ g=g' := by omega

theorem packedIntermediate (r k t h : Nat) (hr : r < 32) (hk : k < 4) (ht : t < 3) (hh : h < 2) :
    t*64 + r*2 + h < 192 ∧ t*32+r < 96 ∧ k*16+15 < 64 ∧ k*8+7 < 32 := by omega

theorem packedSizes : 3*(2048/2 + 2048/16) + 4 + 12 = 3472 ∧
    3*(512/2 + 512/16) + 4 + 12 = 880 ∧ 3472 % 16 = 0 ∧ 880 % 16 = 0 := by decide

theorem laneAssignment (j c : Nat) (hj : j < 24) (hc : c < 4) :
    let tid := (j%16)*4+c
    let iteration := j/16
    tid < 64 ∧ iteration < 2 ∧ tid%4=c ∧ tid/4 + iteration*16=j ∧ j/8<3 ∧ j%8<8 := by dsimp; omega

theorem stageWait (step steps : Nat) (h : step < steps) :
    let commits := 2+step
    let complete := commits-1
    step < complete ∧ complete ≤ steps ∧
    (step+2 < steps → step+2 ≠ step ∧ (step+2)%3 ≠ step%3) ∧
    (step+3 < steps → step+1 < steps ∧ (step+3)%3=step%3) ∧
    (step+1=steps → complete=steps) := by dsimp; omega

theorem reorder (i : BitVec 32) (h : i < 512) :
    let p := i ^^^ (i >>> 5)
    p < 512 ∧ p ^^^ (p >>> 5) = i := by bv_decide

theorem firstQuery (mask : BitVec 32) (h : mask < 16) (nz : mask ≠ 0) :
    let a := decide (mask &&& 1 = 1)
    let b := decide (mask &&& 3 = 2)
    let c := decide (mask &&& 7 = 4)
    let d := decide (mask &&& 15 = 8)
    (a || b || c || d) ∧ !(a && b || a && c || a && d || b && c || b && d || c && d) := by
  bv_decide

theorem sparseCount (common single : Nat) (h : common + single ≤ 2048) :
    let sum := common + 65536*single
    sum < 2^32 ∧ sum%65536 = common ∧ sum/65536 = single := by dsimp; omega

theorem sparseScatter (common single c s : Nat) (h : common + single ≤ 2048)
    (hc : c < common) (hs : s < single) :
    c < common + s ∧ common+s < common+single ∧ common+s < 2048 := by omega

theorem firstOccurrence (lane lane' round round' : Nat) (h : lane < 32) (h' : lane' < 32) :
    lane + 32*round < lane' + 32*round' ↔
      round < round' ∨ (round = round' ∧ lane < lane') := by omega

theorem sparseCapacity (n0 n1 n2 n3 : Nat)
    (a : n0 ≤ 512) (b : n1 ≤ 512) (c : n2 ≤ 512) (d : n3 ≤ 512) :
    n0+n1+n2+n3 ≤ 2048 ∧ n0+n1+n2+n3 < 4096 := by omega

theorem sparseLane (warp lane j : Nat) (hw : warp < 4) (hl : lane < 32) (hj : j < 16) :
    warp*512 + lane + 32*j < 2048 ∧ warp*512 + lane*16 + j < 2048 ∧
    (lane*16+j) / 16 = lane ∧ (lane*16+j) % 16 = j ∧
    (lane+32*j) % 32 = lane ∧ (lane+32*j) / 32 = j := by omega

theorem sealBounds (lo : Nat) (h : lo < 64) : 2*lo+1 < 128 := by omega

end Nvfp4
