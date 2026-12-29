import Std

/- Familia de máscaras por segmentos de Huang et al., ecuación 1.
   El coste cuenta pares permitidos, no FLOPs ejecutados en CUDA. -/
namespace Segmentos

-- Por fila hay una clave por segmento completo anterior y el prefijo local.
-- Suma cerrada para m segmentos completos y una cola de r tokens.
def coste (n k : Nat) : Nat :=
  let m := n / k
  let r := n % k
  m * (k * (k+1) / 2) + k * (m * (m-1) / 2) + m * r + r * (r+1) / 2

def buscar (n : Nat) : Nat × Nat :=
  (List.range n).foldl (fun best idx =>
    let k := idx + 1
    let c := coste n k
    if c < best.snd then (k, c) else best) (1, coste n 1)

#eval buscar 1000
example : coste 1000 32 = 31532 := by decide

def permitido (i j : Nat) : Prop :=
  j ≤ i ∧ (i / 32 = j / 32 ∨ j % 32 = 31)

theorem causal (i j : Nat) (h : permitido i j) : j ≤ i := h.1
theorem diagonal (i : Nat) : permitido i i := ⟨Nat.le_refl i, Or.inl rfl⟩

-- Dos capas consecutivas permiten un camino de j a i. La cota p ≤ i
-- garantiza que el intermediario existe incluso con el último segmento incompleto.
theorem dosCapas (i j : Nat) (h : j ≤ i) :
    ∃ p, permitido i p ∧ permitido p j := by
  by_cases same : i / 32 = j / 32
  · exact ⟨j, ⟨h, Or.inl same⟩, diagonal j⟩
  · refine ⟨j / 32 * 32 + 31, ?_⟩
    unfold permitido
    omega

#print axioms dosCapas
end Segmentos
