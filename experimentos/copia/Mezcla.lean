import Std

/- Mezcla bayesiana de dos predictores, en aritmética racional exacta.
   Cada par contiene las probabilidades del mismo token observado, dado el
   mismo prefijo. No modelamos los tensores, los logaritmos ni el redondeo. -/
namespace Mezcla

structure Paso where
  p : Rat
  q : Rat
  hp : 0 < p
  hq : 0 < q

-- a y b son los pesos sin normalizar ANTES de observar el siguiente token.
def pred (a b p q : Rat) : Rat := (a * p + b * q) / (a + b)

-- Síntesis dentro de la familia w*p + (1-w)*q. Si la predicción debe
-- conservar la suma de las masas conjuntas para cualquier par de salidas,
-- el único peso posible es la fracción de masa anterior del primer experto.
theorem deriveGate (a b w : Rat) (h : a + b ≠ 0) :
    (∀ p q : Rat, (a+b) * (w*p + (1-w)*q) = a*p + b*q) ↔ w = a / (a+b) := by
  have hc : a / (a+b) * (a+b) = a := Rat.div_mul_cancel h
  constructor
  · intro step
    have key := step 1 0
    have hw : w * (a+b) = a := by grind
    rw [← Rat.mul_div_cancel (a := w) h, hw]
  · intro hw p q
    grind

def online : List Paso → Rat → Rat → Rat
  | [], _, _ => 1
  | t :: ts, a, b =>
    pred a b t.p t.q * online ts (a * t.p) (b * t.q)

def prob (f : Paso → Rat) : List Paso → Rat
  | [] => 1
  | t :: ts => f t * prob f ts

theorem telescope (xs : List Paso) (a b : Rat) (ha : 0 < a) (hb : 0 < b) :
    (a + b) * online xs a b = a * prob Paso.p xs + b * prob Paso.q xs := by
  induction xs generalizing a b with
  | nil => simp [online, prob]
  | cons t ts ih =>
    have h : a + b ≠ 0 := by grind
    have hc : (a + b) * pred a b t.p t.q = a * t.p + b * t.q := by
      rw [Rat.mul_comm, pred, Rat.div_mul_cancel h]
    rw [online, ← Rat.mul_assoc, hc, ih _ _ (Rat.mul_pos ha t.hp) (Rat.mul_pos hb t.hq)]
    simp only [prob, Rat.mul_assoc]

theorem positive (xs : List Paso) : 0 < prob Paso.p xs ∧ 0 < prob Paso.q xs := by
  induction xs with
  | nil => exact ⟨by decide, by decide⟩
  | cons t ts ih => exact ⟨Rat.mul_pos t.hp ih.1, Rat.mul_pos t.hq ih.2⟩

-- Cada probabilidad de secuencia está acotada por el doble de la mezcla.
theorem oneBit (xs : List Paso) :
    prob Paso.p xs ≤ 2 * online xs 1 1 ∧ prob Paso.q xs ≤ 2 * online xs 1 1 := by
  have h := telescope xs 1 1 (by decide) (by decide)
  have hp := positive xs
  grind

-- El requisito de cubrir ambos extremos con un factor dos fija el prior.
theorem uniquePrior (a : Rat) (left : 1 ≤ 2 * a) (right : 1 ≤ 2 * (1 - a)) :
    a = 1 / 2 := by grind

#print axioms oneBit
#print axioms uniquePrior
#print axioms deriveGate

end Mezcla
