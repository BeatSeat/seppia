import Std

namespace G4

-- Distinct, contiguous buffers. The launch uses 128 threads per CTA.
theorem launch (g i : Nat) (hi : i < g) :
    i / 128 < (g + 127) / 128 ∧ i % 128 < 128 ∧
    i / 128 * 128 + i % 128 = i := by omega

theorem addresses (g i j : Nat) (hi : i < g) (hj : j < 8) :
    16*i+2*j < 16*g ∧ 16*i+2*j+1 < 16*g ∧
    8*i+j < 8*g ∧ i < g := by omega

theorem fp8_addresses (g i j : Nat) (hi : i < g) (hj : j < 16) :
    16*i+j < 16*g := by omega

theorem disjoint (i k j l : Nat) (hne : i ≠ k) (hj : j < 8) (hl : l < 8) :
    8*i+j ≠ 8*k+l ∧ 16*i+2*j ≠ 16*k+2*l+1 := by omega

theorem fp8_disjoint (i k j l : Nat) (hne : i ≠ k) (hj : j < 16) (hl : l < 16) :
    16*i+j ≠ 16*k+l := by omega

theorem nibble_roundtrip (lo hi : BitVec 4) :
    let b := lo.zeroExtend 8 ||| (hi.zeroExtend 8 <<< 4)
    b.extractLsb' 0 4 = lo ∧ b.extractLsb' 4 4 = hi := by bv_decide

-- 64-bit address arithmetic covers the entire positive signed int group range.
theorem no_overflow (g i : Nat) (hg : g ≤ 2147483647) (hi : i < g) :
    4*(16*i+15)+3 < 2^64 ∧ 8*i+7 < 2^64 ∧
    ((g+127)/128)*128 ≤ 2^32 := by omega

-- Accepted drafts plus the verifier's extra token must fit the remaining window.
theorem verify_window (pos ctx accepted proposed : Nat) (ha : accepted ≤ proposed)
    (h : pos + proposed < ctx) : pos + accepted + 1 ≤ ctx := by omega
end G4
