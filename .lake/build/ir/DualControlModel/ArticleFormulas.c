// Lean compiler output
// Module: DualControlModel.ArticleFormulas
// Imports: Init Mathlib
#include <lean/lean.h>
#if defined(__clang__)
#pragma clang diagnostic ignored "-Wunused-parameter"
#pragma clang diagnostic ignored "-Wunused-label"
#elif defined(__GNUC__) && !defined(__CLANG__)
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wunused-label"
#pragma GCC diagnostic ignored "-Wunused-but-set-variable"
#endif
#ifdef __cplusplus
extern "C" {
#endif
extern lean_object* l___private_Mathlib_Data_Real_Basic_0__Real_zero;
LEAN_EXPORT lean_object* l_DualControlModel_Article_baselineUpdate___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* l_DualControlModel_Article_upperLimit(lean_object*, lean_object*);
LEAN_EXPORT lean_object* l_DualControlModel_Article_lowerLimit(lean_object*, lean_object*);
LEAN_EXPORT lean_object* l_DualControlModel_Article_baselineUpdate(uint8_t, lean_object*, lean_object*);
lean_object* l_Real_definition____x40_Mathlib_Data_Real_Basic___hyg_3258_(lean_object*, lean_object*);
lean_object* l_abs___at_Real_nnabs___spec__1(lean_object*);
lean_object* l_Real_definition____x40_Mathlib_Data_Real_Basic___hyg_579_(lean_object*);
LEAN_EXPORT lean_object* l_DualControlModel_Article_cusumStep(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* l_DualControlModel_Article_cusumThreshold(lean_object*, lean_object*);
lean_object* l_Real_definition____x40_Mathlib_Data_Real_Basic___hyg_664_(lean_object*, lean_object*);
lean_object* l_Real_definition____x40_Mathlib_Data_Real_Basic___hyg_471_(lean_object*, lean_object*);
LEAN_EXPORT lean_object* l_DualControlModel_Article_upperLimit(lean_object* x_1, lean_object* x_2) {
_start:
{
lean_object* x_3; 
x_3 = l_Real_definition____x40_Mathlib_Data_Real_Basic___hyg_471_(x_1, x_2);
return x_3;
}
}
LEAN_EXPORT lean_object* l_DualControlModel_Article_lowerLimit(lean_object* x_1, lean_object* x_2) {
_start:
{
lean_object* x_3; lean_object* x_4; 
x_3 = l_Real_definition____x40_Mathlib_Data_Real_Basic___hyg_579_(x_2);
x_4 = l_Real_definition____x40_Mathlib_Data_Real_Basic___hyg_471_(x_1, x_3);
return x_4;
}
}
LEAN_EXPORT lean_object* l_DualControlModel_Article_cusumStep(lean_object* x_1, lean_object* x_2, lean_object* x_3, lean_object* x_4) {
_start:
{
lean_object* x_5; lean_object* x_6; lean_object* x_7; lean_object* x_8; lean_object* x_9; lean_object* x_10; lean_object* x_11; lean_object* x_12; 
x_5 = l_Real_definition____x40_Mathlib_Data_Real_Basic___hyg_579_(x_3);
x_6 = l_Real_definition____x40_Mathlib_Data_Real_Basic___hyg_471_(x_2, x_5);
x_7 = l_abs___at_Real_nnabs___spec__1(x_6);
x_8 = l_Real_definition____x40_Mathlib_Data_Real_Basic___hyg_471_(x_1, x_7);
x_9 = l_Real_definition____x40_Mathlib_Data_Real_Basic___hyg_579_(x_4);
x_10 = l_Real_definition____x40_Mathlib_Data_Real_Basic___hyg_471_(x_8, x_9);
x_11 = l___private_Mathlib_Data_Real_Basic_0__Real_zero;
x_12 = l_Real_definition____x40_Mathlib_Data_Real_Basic___hyg_3258_(x_11, x_10);
return x_12;
}
}
LEAN_EXPORT lean_object* l_DualControlModel_Article_cusumThreshold(lean_object* x_1, lean_object* x_2) {
_start:
{
lean_object* x_3; 
x_3 = l_Real_definition____x40_Mathlib_Data_Real_Basic___hyg_664_(x_1, x_2);
return x_3;
}
}
LEAN_EXPORT lean_object* l_DualControlModel_Article_baselineUpdate(uint8_t x_1, lean_object* x_2, lean_object* x_3) {
_start:
{
if (x_1 == 0)
{
lean_inc(x_3);
return x_3;
}
else
{
lean_inc(x_2);
return x_2;
}
}
}
LEAN_EXPORT lean_object* l_DualControlModel_Article_baselineUpdate___boxed(lean_object* x_1, lean_object* x_2, lean_object* x_3) {
_start:
{
uint8_t x_4; lean_object* x_5; 
x_4 = lean_unbox(x_1);
lean_dec(x_1);
x_5 = l_DualControlModel_Article_baselineUpdate(x_4, x_2, x_3);
lean_dec(x_3);
lean_dec(x_2);
return x_5;
}
}
lean_object* initialize_Init(uint8_t builtin, lean_object*);
lean_object* initialize_Mathlib(uint8_t builtin, lean_object*);
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_DualControlModel_ArticleFormulas(uint8_t builtin, lean_object* w) {
lean_object * res;
if (_G_initialized) return lean_io_result_mk_ok(lean_box(0));
_G_initialized = true;
res = initialize_Init(builtin, lean_io_mk_world());
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_Mathlib(builtin, lean_io_mk_world());
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
