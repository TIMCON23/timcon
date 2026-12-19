import Lake
open Lake DSL

package «timcon-formula-checks» where

require mathlib from git
  "https://github.com/leanprover-community/mathlib4.git" @ "v4.19.0"

lean_lib DualControlModel
