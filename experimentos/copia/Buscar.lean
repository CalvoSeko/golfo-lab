import Mezcla

/- Dos expertos con cambio simétrico. Las masas no se normalizan entre pasos.
   El sufijo puntuado puede empezar después de un prefijo usado como contexto.
   Las cotas son de verosimilitud en aritmética racional exacta. -/
namespace Buscar
open Mezcla

-- x e y ya incluyen la probabilidad del token observado.
def move (h x y : Rat) : Rat := x * (1-h) + y * h

theorem conserve (h x y : Rat) : move h x y + move h y x = x + y := by
  unfold move
  grind

-- Condición sin divisiones. Con masas positivas equivale a una cota por
-- debajo de ambas fracciones del total.
def Covered (h a b : Rat) : Prop := h * (a+b) ≤ a ∧ h * (a+b) ≤ b

private theorem lower (h x y : Rat) (hh : h ≤ 1/2) (hx : 0 < x) :
    h * (x+y) ≤ move h x y := by
  have hr : h ≤ 1-h := by grind
  have key := Rat.mul_le_mul_of_nonneg_left hr (Rat.le_of_lt hx)
  unfold move
  grind

theorem posteriorFloor (h a b : Rat) (t : Paso) (hh : 0 < h) (hs : h ≤ 1/2)
    (ha : 0 < a) (hb : 0 < b) :
    let c := move h (a*t.p) (b*t.q)
    let d := move h (b*t.q) (a*t.p)
    0 < c ∧ 0 < d ∧ Covered h c d ∧ h ≤ c/(c+d) ∧ h ≤ d/(c+d) := by
  have hx := Rat.mul_pos ha t.hp
  have hy := Rat.mul_pos hb t.hq
  have ht : 0 < a*t.p + b*t.q := by grind
  have key := Rat.mul_pos hh ht
  have l := lower h (a*t.p) (b*t.q) hs hx
  have r := lower h (b*t.q) (a*t.p) hs hy
  dsimp only [Covered]
  rw [conserve]
  have ne : a*t.p + b*t.q ≠ 0 := by grind
  have lc := Rat.div_mul_cancel (a := move h (a*t.p) (b*t.q)) ne
  have rc := Rat.div_mul_cancel (a := move h (b*t.q) (a*t.p)) ne
  refine ⟨by grind, by grind, ⟨l, by grind⟩, ?_, ?_⟩
  · exact Rat.le_of_mul_le_mul_right (by rw [lc]; exact l) ht
  · exact Rat.le_of_mul_le_mul_right (by rw [rc]; grind) ht

def switched (h : Rat) : List Paso → Rat → Rat → Rat
  | [], _, _ => 1
  | t :: ts, a, b =>
    pred a b t.p t.q * switched h ts (move h (a*t.p) (b*t.q)) (move h (b*t.q) (a*t.p))

-- Conservar solo la trayectoria que sigue siempre al mismo experto.
private theorem pathStep (h a p y u : Rat) (hh : 0 < h) (hy : 0 < y)
    (hu : 0 < u) : a * (1-h) * (p*u) ≤ move h (a*p) y * u := by
  have add := Rat.mul_pos (Rat.mul_pos hy hh) hu
  unfold move
  grind

theorem paths (h : Rat) (xs : List Paso) (a b : Rat)
    (hh : 0 < h) (hs : h ≤ 1/2) (ha : 0 < a) (hb : 0 < b) :
    a * (1-h)^xs.length * prob Paso.p xs ≤ (a+b) * switched h xs a b ∧
    b * (1-h)^xs.length * prob Paso.q xs ≤ (a+b) * switched h xs a b := by
  induction xs generalizing a b with
  | nil => simp only [switched, prob, List.length_nil, Rat.pow_zero, Rat.mul_one]; grind
  | cons t ts ih =>
    obtain ⟨hc, hd, _⟩ := posteriorFloor h a b t hh hs ha hb
    have tail := ih _ _ hc hd
    have hp := positive ts
    have hr : 0 < 1-h := by grind
    have pow : 0 < (1-h)^ts.length := Rat.pow_pos hr
    have hsum : a+b ≠ 0 := by grind
    have step : (a+b) * pred a b t.p t.q = a*t.p + b*t.q := by
      rw [Rat.mul_comm, pred, Rat.div_mul_cancel hsum]
    rw [switched, ← Rat.mul_assoc, step, ← conserve h (a*t.p) (b*t.q)]
    simp only [prob, List.length_cons, Rat.pow_succ]
    constructor
    · apply Rat.le_trans _ tail.1
      have key := pathStep h a t.p (b*t.q) _ hh (Rat.mul_pos hb t.hq) (Rat.mul_pos pow hp.1)
      grind
    · apply Rat.le_trans _ tail.2
      have key := pathStep h b t.q (a*t.p) _ hh (Rat.mul_pos ha t.hp) (Rat.mul_pos pow hp.2)
      grind

theorem suffixBound (h : Rat) (xs : List Paso) (a b : Rat)
    (hh : 0 < h) (hs : h ≤ 1/2) (ha : 0 < a) (hb : 0 < b) (init : Covered h a b) :
    h * (1-h)^xs.length * prob Paso.p xs ≤ switched h xs a b ∧
    h * (1-h)^xs.length * prob Paso.q xs ≤ switched h xs a b := by
  have key := paths h xs a b hh hs ha hb
  have pos := positive xs
  have total : 0 < a+b := by grind
  have r : 0 < (1-h)^xs.length := Rat.pow_pos (by grind)
  have l1 := Rat.mul_le_mul_of_nonneg_right init.1 (Rat.le_of_lt r)
  have l2 := Rat.mul_le_mul_of_nonneg_right init.2 (Rat.le_of_lt r)
  constructor
  · apply Rat.le_of_mul_le_mul_left _ total
    have lo := Rat.le_trans (Rat.mul_le_mul_of_nonneg_right l1 (Rat.le_of_lt pos.1)) key.1
    grind
  · apply Rat.le_of_mul_le_mul_left _ total
    have lo := Rat.le_trans (Rat.mul_le_mul_of_nonneg_right l2 (Rat.le_of_lt pos.2)) key.2
    grind

-- La prueba del criterio entero se hace para una longitud arbitraria m.
-- De este modo no hay que expandir las potencias de grado 1000 en Rat.
private theorem crossPower (d h : Rat) (hd : h*d = 1) (m : Nat) :
    (1-h)^m * d^m = (d-1)^m := by
  induction m with
  | zero => simp
  | succ m ih =>
    simp only [Rat.pow_succ]
    have step : (1-h)*d = d-1 := by grind
    rw [← ih, ← step]
    grind

private theorem certificate (d m : Nat) (hd : 2 ≤ d)
    (check : d^(m+1) ≤ 4096 * (d-1)^m) :
    1 ≤ 4096 * ((1 / (d : Rat)) * (1-1/(d : Rat))^m) := by
  have pos : 0 < (d : Rat) := Rat.natCast_pos.mpr (by omega)
  have he : ((d-1 : Nat) : Rat) + 1 = (d : Rat) := by
    rw [← Rat.natCast_ofNat (a := 1), ← Rat.natCast_add, Nat.sub_add_cancel (by omega)]
  have delta : ((d-1 : Nat) : Rat) = (d : Rat)-1 := by grind
  have cast := Rat.natCast_le_natCast.mpr check
  rw [Rat.natCast_pow, Rat.natCast_mul, Rat.natCast_ofNat, Rat.natCast_pow, delta] at cast
  have inv := Rat.div_mul_cancel (a := 1) (Rat.ne_of_gt pos)
  have power := crossPower _ _ inv m
  have factor : 4096 * ((1 / (d : Rat)) * (1-1/(d : Rat))^m) * (d : Rat)^(m+1) =
      4096 * ((d : Rat)-1)^m := by
    rw [Rat.pow_succ, ← power]
    grind
  apply Rat.le_of_mul_le_mul_right _ (Rat.pow_pos (n := m+1) pos)
  rw [Rat.one_mul, factor]
  exact cast

private theorem shorter (r : Rat) (hr : 0 < r) (hr1 : r ≤ 1) (n m : Nat) (hn : n ≤ m) :
    r^m ≤ r^n := by
  induction hn with
  | refl => exact Rat.le_refl
  | @step i _ ih =>
    have next := Rat.mul_le_mul_of_nonneg_left hr1 (Rat.pow_nonneg (n := i) (Rat.le_of_lt hr))
    rw [Rat.mul_one] at next
    rw [Rat.pow_succ]
    exact Rat.le_trans next ih

private theorem scale (r x y : Rat) (hx : 0 < x)
    (cert : 1 ≤ 4096 * r) (path : r*x ≤ y) : x ≤ 4096*y := by
  have l := Rat.mul_le_mul_of_nonneg_right cert (Rat.le_of_lt hx)
  have u := Rat.mul_le_mul_of_nonneg_left path (by decide : (0 : Rat) ≤ 4096)
  rw [Rat.one_mul, Rat.mul_assoc] at l
  exact Rat.le_trans l u

def candidates : List Nat := [64, 128, 256, 512, 1024, 2048, 4096, 8192]

def accepted (d : Nat) : Bool :=
  decide (2 ≤ d ∧ d ^ 1001 ≤ 4096 * (d-1) ^ 1000)

private theorem inverseRange (d : Nat) (hd : 2 ≤ d) :
    0 < 1 / (d : Rat) ∧ 1 / (d : Rat) ≤ 1/2 := by
  have hd' : (2 : Rat) ≤ (d : Rat) := Rat.natCast_le_natCast.mpr hd
  have pd : 0 < (d : Rat) := Rat.natCast_pos.mpr (by omega)
  constructor
  · exact (Rat.lt_div_iff pd).mpr (by simp; decide)
  · apply Rat.le_of_mul_le_mul_right _ pd
    rw [Rat.div_mul_cancel (Rat.ne_of_gt pd)]
    grind

-- Un factor 4096 en probabilidad equivale a 12 bits en pérdida logarítmica.
set_option exponentiation.threshold 1100 in
theorem twelveBits (d : Nat) (ok : accepted d = true) (xs : List Paso)
    (n : xs.length ≤ 1000) (a b : Rat) (ha : 0 < a) (hb : 0 < b)
    (init : Covered (1/(d : Rat)) a b) :
    prob Paso.p xs ≤ 4096 * switched (1/(d : Rat)) xs a b ∧
    prob Paso.q xs ≤ 4096 * switched (1/(d : Rat)) xs a b := by
  unfold accepted at ok
  obtain ⟨hd, check⟩ := of_decide_eq_true ok
  obtain ⟨hh, hs⟩ := inverseRange d hd
  have hr : 0 < 1-1/(d : Rat) := by grind only
  have hr1 : 1-1/(d : Rat) ≤ 1 := by grind only
  have total := certificate d 1000 hd check
  have power := shorter _ hr hr1 _ _ n
  have up := Rat.mul_le_mul_of_nonneg_left power (Rat.le_of_lt hh)
  have cert := Rat.le_trans total (Rat.mul_le_mul_of_nonneg_left up (by decide))
  have bound := suffixBound _ xs a b hh hs ha hb init
  have pos := positive xs
  exact ⟨scale _ _ _ pos.1 cert bound.1, scale _ _ _ pos.2 cert bound.2⟩

-- El contexto reutilizado actualiza las masas sin volver a puntuarse.
def advance (h : Rat) : List Paso → Rat → Rat → Rat × Rat
  | [], a, b => (a, b)
  | t :: ts, a, b =>
    advance h ts (move h (a*t.p) (b*t.q)) (move h (b*t.q) (a*t.p))

theorem coveredAfter (h : Rat) (prefixes : List Paso) (a b : Rat)
    (hh : 0 < h) (hs : h ≤ 1/2) (ha : 0 < a) (hb : 0 < b) (init : Covered h a b) :
    let w := advance h prefixes a b
    0 < w.1 ∧ 0 < w.2 ∧ Covered h w.1 w.2 := by
  induction prefixes generalizing a b with
  | nil => exact ⟨ha, hb, init⟩
  | cons t ts ih =>
    obtain ⟨hc, hd, floor, _⟩ := posteriorFloor h a b t hh hs ha hb
    exact ih _ _ hc hd floor

-- Desde masas iniciales iguales, la garantía vale para cualquier contexto
-- previo, incluso vacío. Solo se limita el número de tokens puntuados.
theorem rollingBound (d : Nat) (ok : accepted d = true) (warmup xs : List Paso)
    (n : xs.length ≤ 1000) :
    let h := 1 / (d : Rat)
    let w := advance h warmup 1 1
    0 < w.1 ∧ 0 < w.2 ∧ Covered h w.1 w.2 ∧
      prob Paso.p xs ≤ 4096 * switched h xs w.1 w.2 ∧
      prob Paso.q xs ≤ 4096 * switched h xs w.1 w.2 := by
  have hd : 2 ≤ d := by
    unfold accepted at ok
    exact (of_decide_eq_true ok).1
  obtain ⟨hh, hs⟩ := inverseRange d hd
  have init : Covered (1 / (d : Rat)) 1 1 := by unfold Covered; grind
  obtain ⟨ha, hb, floor⟩ := coveredAfter _ warmup 1 1 hh hs (by decide) (by decide) init
  exact ⟨ha, hb, floor, twelveBits d ok xs n _ _ ha hb floor⟩

set_option exponentiation.threshold 1100 in
theorem acceptedList : candidates.filter accepted = [512, 1024, 2048] := by decide

#print axioms posteriorFloor
#print axioms suffixBound
#print axioms twelveBits
#print axioms rollingBound
#print axioms acceptedList
end Buscar

def main : IO Unit := do
  for d in Buscar.candidates.filter Buscar.accepted do
    IO.println s!"ACCEPT {d}"
