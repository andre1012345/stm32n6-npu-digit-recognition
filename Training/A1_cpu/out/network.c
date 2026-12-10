/**
  ******************************************************************************
  * @file    network.c
  * @author  AST Embedded Analytics Research Platform
  * @date    2026-12-10T16:54:05+0100
  * @brief   AI Tool Automatic Code Generator for Embedded NN computing
  ******************************************************************************
  * @attention
  *
  * Copyright (c) 2026 STMicroelectronics.
  * All rights reserved.
  *
  * This software is licensed under terms that can be found in the LICENSE file
  * in the root directory of this software component.
  * If no LICENSE file comes with this software, it is provided AS-IS.
  ******************************************************************************
  */


#include "network.h"
#include "network_data.h"

#include "ai_platform.h"
#include "ai_platform_interface.h"
#include "ai_math_helpers.h"

#include "core_common.h"
#include "core_convert.h"

#include "layers.h"



#undef AI_NET_OBJ_INSTANCE
#define AI_NET_OBJ_INSTANCE g_network
 
#undef AI_NETWORK_MODEL_SIGNATURE
#define AI_NETWORK_MODEL_SIGNATURE     "0x6ea464111de716029ca69f606deece2f"

#ifndef AI_TOOLS_REVISION_ID
#define AI_TOOLS_REVISION_ID     ""
#endif

#undef AI_TOOLS_DATE_TIME
#define AI_TOOLS_DATE_TIME   "2026-12-10T16:54:05+0100"

#undef AI_TOOLS_COMPILE_TIME
#define AI_TOOLS_COMPILE_TIME    __DATE__ " " __TIME__

#undef AI_NETWORK_N_BATCHES
#define AI_NETWORK_N_BATCHES         (1)

static ai_ptr g_network_activations_map[1] = AI_C_ARRAY_INIT;
static ai_ptr g_network_weights_map[1] = AI_C_ARRAY_INIT;



/**  Array declarations section  **********************************************/
/* Array#0 */
AI_ARRAY_OBJ_DECLARE(
  input_output_array, AI_ARRAY_FORMAT_S8|AI_FMT_FLAG_IS_IO,
  NULL, NULL, 3073, AI_STATIC)

/* Array#1 */
AI_ARRAY_OBJ_DECLARE(
  functional_1_conv2d_1_Relu0_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 4096, AI_STATIC)

/* Array#2 */
AI_ARRAY_OBJ_DECLARE(
  functional_1_conv2d_1_2_Relu0_pad_before_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 5184, AI_STATIC)

/* Array#3 */
AI_ARRAY_OBJ_DECLARE(
  functional_1_conv2d_1_2_Relu0_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 2048, AI_STATIC)

/* Array#4 */
AI_ARRAY_OBJ_DECLARE(
  functional_1_conv2d_2_1_Relu0_pad_before_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 3200, AI_STATIC)

/* Array#5 */
AI_ARRAY_OBJ_DECLARE(
  functional_1_conv2d_2_1_Relu0_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 4096, AI_STATIC)

/* Array#6 */
AI_ARRAY_OBJ_DECLARE(
  functional_1_global_average_pooling2d_1_Mean0_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 64, AI_STATIC)

/* Array#7 */
AI_ARRAY_OBJ_DECLARE(
  functional_1_dense_1_Relu0_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 64, AI_STATIC)

/* Array#8 */
AI_ARRAY_OBJ_DECLARE(
  functional_1_output_1_BiasAdd0_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 10, AI_STATIC)

/* Array#9 */
AI_ARRAY_OBJ_DECLARE(
  functional_1_output_1_BiasAdd0_0_conversion_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 10, AI_STATIC)

/* Array#10 */
AI_ARRAY_OBJ_DECLARE(
  output_QuantizeLinear_Input_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 10, AI_STATIC)

/* Array#11 */
AI_ARRAY_OBJ_DECLARE(
  output_QuantizeLinear_Input_0_conversion_output_array, AI_ARRAY_FORMAT_S8|AI_FMT_FLAG_IS_IO,
  NULL, NULL, 10, AI_STATIC)

/* Array#12 */
AI_ARRAY_OBJ_DECLARE(
  functional_1_conv2d_1_Relu0_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 432, AI_STATIC)

/* Array#13 */
AI_ARRAY_OBJ_DECLARE(
  functional_1_conv2d_1_Relu0_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 16, AI_STATIC)

/* Array#14 */
AI_ARRAY_OBJ_DECLARE(
  functional_1_conv2d_1_2_Relu0_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 4608, AI_STATIC)

/* Array#15 */
AI_ARRAY_OBJ_DECLARE(
  functional_1_conv2d_1_2_Relu0_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 32, AI_STATIC)

/* Array#16 */
AI_ARRAY_OBJ_DECLARE(
  functional_1_conv2d_2_1_Relu0_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 18432, AI_STATIC)

/* Array#17 */
AI_ARRAY_OBJ_DECLARE(
  functional_1_conv2d_2_1_Relu0_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 64, AI_STATIC)

/* Array#18 */
AI_ARRAY_OBJ_DECLARE(
  functional_1_dense_1_Relu0_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 4096, AI_STATIC)

/* Array#19 */
AI_ARRAY_OBJ_DECLARE(
  functional_1_dense_1_Relu0_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 64, AI_STATIC)

/* Array#20 */
AI_ARRAY_OBJ_DECLARE(
  functional_1_output_1_BiasAdd0_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 640, AI_STATIC)

/* Array#21 */
AI_ARRAY_OBJ_DECLARE(
  functional_1_output_1_BiasAdd0_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 10, AI_STATIC)

/* Array#22 */
AI_ARRAY_OBJ_DECLARE(
  functional_1_conv2d_1_Relu0_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 256, AI_STATIC)

/* Array#23 */
AI_ARRAY_OBJ_DECLARE(
  functional_1_conv2d_1_Relu0_scratch1_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 1024, AI_STATIC)

/* Array#24 */
AI_ARRAY_OBJ_DECLARE(
  functional_1_conv2d_1_2_Relu0_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 832, AI_STATIC)

/* Array#25 */
AI_ARRAY_OBJ_DECLARE(
  functional_1_conv2d_1_2_Relu0_scratch1_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 1024, AI_STATIC)

/* Array#26 */
AI_ARRAY_OBJ_DECLARE(
  functional_1_conv2d_2_1_Relu0_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 1664, AI_STATIC)

/* Array#27 */
AI_ARRAY_OBJ_DECLARE(
  functional_1_dense_1_Relu0_scratch0_array, AI_ARRAY_FORMAT_S16,
  NULL, NULL, 384, AI_STATIC)

/* Array#28 */
AI_ARRAY_OBJ_DECLARE(
  functional_1_output_1_BiasAdd0_scratch0_array, AI_ARRAY_FORMAT_S16,
  NULL, NULL, 60, AI_STATIC)

/**  Array metadata declarations section  *************************************/
/* Int quant #0 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(functional_1_conv2d_1_2_Relu0_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.07981660962104797f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #1 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(functional_1_conv2d_1_2_Relu0_pad_before_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.024762677028775215f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #2 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(functional_1_conv2d_1_2_Relu0_scratch1_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.07981660962104797f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #3 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(functional_1_conv2d_1_2_Relu0_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 32,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0036319363862276077f, 0.009170250967144966f, 0.006681449245661497f, 0.0034967053215950727f, 0.004650418646633625f, 0.004445679485797882f, 0.002884823130443692f, 0.006094377022236586f, 0.0031307118479162455f, 0.0061768535524606705f, 0.003600462106987834f, 0.006200280040502548f, 0.004096341319382191f, 0.0024752377066761255f, 0.00331343081779778f, 0.006438909098505974f, 0.0054549528285861015f, 0.004429806489497423f, 0.0025446629151701927f, 0.004531071055680513f, 0.002593334298580885f, 0.004756626673042774f, 0.005125186871737242f, 0.005740323569625616f, 0.0026727698277682066f, 0.004874741658568382f, 0.004672677721828222f, 0.0038677011616528034f, 0.003868606174364686f, 0.006963376421481371f, 0.008691337890923023f, 0.0049760546535253525f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #4 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(functional_1_conv2d_1_Relu0_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.024762677028775215f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #5 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(functional_1_conv2d_1_Relu0_scratch1_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.024762677028775215f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #6 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(functional_1_conv2d_1_Relu0_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 16,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0036307123955339193f, 0.0027729009743779898f, 0.003183535533025861f, 0.0025054477155208588f, 0.0033833030611276627f, 0.0024334348272532225f, 0.006550249177962542f, 0.002886110218241811f, 0.00428430363535881f, 0.0028854000847786665f, 0.002544002141803503f, 0.0031110935378819704f, 0.003265348495915532f, 0.00378225976601243f, 0.0028696327935904264f, 0.003421428380534053f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #7 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(functional_1_conv2d_2_1_Relu0_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.2668457627296448f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #8 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(functional_1_conv2d_2_1_Relu0_pad_before_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.07981660962104797f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #9 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(functional_1_conv2d_2_1_Relu0_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 64,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0028401301242411137f, 0.0018138777231797576f, 0.006229155231267214f, 0.007327806670218706f, 0.002358849626034498f, 0.0019838642328977585f, 0.0105365589261055f, 0.005090378224849701f, 0.003979312255978584f, 0.001654917374253273f, 0.0043935226276516914f, 0.004700826480984688f, 0.0036073948722332716f, 0.003197575220838189f, 0.0038894431199878454f, 0.001759250182658434f, 0.004450405947864056f, 0.004113931208848953f, 0.0012603988870978355f, 0.0015175486914813519f, 0.010035746730864048f, 0.003938486333936453f, 0.004302928224205971f, 0.006792093627154827f, 0.0028483583591878414f, 0.0070119393058121204f, 0.004577165935188532f, 0.0062441835179924965f, 0.0073049175553023815f, 0.004120169207453728f, 0.0036468999460339546f, 0.0019247634336352348f, 0.007848551496863365f, 0.005317163188010454f, 0.0038367770612239838f, 0.005312949884682894f, 0.009083476848900318f, 0.005841846577823162f, 0.0028176303021609783f, 0.0020349137485027313f, 0.0029170645866543055f, 0.0015562227927148342f, 0.00392020121216774f, 0.0061197117902338505f, 0.004054686985909939f, 0.007786788046360016f, 0.004155595321208239f, 0.006174810696393251f, 0.005949980113655329f, 0.005373373162001371f, 0.004281904548406601f, 0.007677656598389149f, 0.0054128458723425865f, 0.0008575468091294169f, 0.006327140610665083f, 0.012553596869111061f, 0.0055287801660597324f, 0.005487446207553148f, 0.005250681657344103f, 0.002459320006892085f, 0.0015090233646333218f, 0.008867580443620682f, 0.003939025104045868f, 0.0041768900118768215f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #10 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(functional_1_dense_1_Relu0_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.05524997040629387f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #11 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(functional_1_dense_1_Relu0_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 64,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0018240882782265544f, 0.005779290571808815f, 0.00482859555631876f, 0.008132182992994785f, 0.004093823488801718f, 0.001680679153650999f, 0.005795113742351532f, 0.004899872932583094f, 0.001981234410777688f, 0.005784384906291962f, 0.002068526344373822f, 0.004210133105516434f, 0.004393358249217272f, 0.003753118449822068f, 0.004627193324267864f, 0.005270649213343859f, 0.005118870176374912f, 0.005078247282654047f, 0.0042527178302407265f, 0.004386849235743284f, 0.001961312023922801f, 0.00458105094730854f, 0.0055742221884429455f, 0.001693793572485447f, 0.0016308126505464315f, 0.0019700077828019857f, 0.0060597979463636875f, 0.0017238040454685688f, 0.0037797654513269663f, 0.003351014107465744f, 0.008344392292201519f, 0.0019006317015737295f, 0.0060667297802865505f, 0.003936436027288437f, 0.0017703708726912737f, 0.005330473650246859f, 0.004256500396877527f, 0.003939843736588955f, 0.0018126204377040267f, 0.005114054307341576f, 0.0017327695386484265f, 0.0017045545391738415f, 0.0018731331219896674f, 0.0022104335948824883f, 0.005043535027652979f, 0.004955495707690716f, 0.0020890042651444674f, 0.0019349780632182956f, 0.004525157622992992f, 0.001977885141968727f, 0.006010299548506737f, 0.003994944039732218f, 0.0021605046931654215f, 0.004659072030335665f, 0.0020431845914572477f, 0.004864231683313847f, 0.003840274177491665f, 0.0019149588188156486f, 0.005707575008273125f, 0.002014573896303773f, 0.0046037775464355946f, 0.004817286506295204f, 0.0030878211837261915f, 0.0016970892902463675f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #12 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(functional_1_global_average_pooling2d_1_Mean0_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.07314962893724442f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #13 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(functional_1_output_1_BiasAdd0_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.19851729273796082f),
    AI_PACK_INTQ_ZP(35)))

/* Int quant #14 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(functional_1_output_1_BiasAdd0_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 10,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0050976150669157505f, 0.005660027731209993f, 0.00624154694378376f, 0.00544945802539587f, 0.0056047397665679455f, 0.005856306292116642f, 0.00457985233515501f, 0.007206343114376068f, 0.004938686266541481f, 0.005463242530822754f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #15 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(input_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.003921568859368563f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #16 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(output_QuantizeLinear_Input_0_conversion_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.003921568859368563f),
    AI_PACK_INTQ_ZP(-128)))

/**  Tensor declarations section  *********************************************/
/* Tensor #0 */
AI_TENSOR_OBJ_DECLARE(
  functional_1_conv2d_1_2_Relu0_bias, AI_STATIC,
  0, 0x0,
  AI_SHAPE_INIT(4, 1, 32, 1, 1), AI_STRIDE_INIT(4, 4, 4, 128, 128),
  1, &functional_1_conv2d_1_2_Relu0_bias_array, NULL)

/* Tensor #1 */
AI_TENSOR_OBJ_DECLARE(
  functional_1_conv2d_1_2_Relu0_output, AI_STATIC,
  1, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 8, 8), AI_STRIDE_INIT(4, 1, 1, 32, 256),
  1, &functional_1_conv2d_1_2_Relu0_output_array, &functional_1_conv2d_1_2_Relu0_output_array_intq)

/* Tensor #2 */
AI_TENSOR_OBJ_DECLARE(
  functional_1_conv2d_1_2_Relu0_pad_before_output, AI_STATIC,
  2, 0x1,
  AI_SHAPE_INIT(4, 1, 16, 18, 18), AI_STRIDE_INIT(4, 1, 1, 16, 288),
  1, &functional_1_conv2d_1_2_Relu0_pad_before_output_array, &functional_1_conv2d_1_2_Relu0_pad_before_output_array_intq)

/* Tensor #3 */
AI_TENSOR_OBJ_DECLARE(
  functional_1_conv2d_1_2_Relu0_scratch0, AI_STATIC,
  3, 0x0,
  AI_SHAPE_INIT(4, 1, 832, 1, 1), AI_STRIDE_INIT(4, 1, 1, 832, 832),
  1, &functional_1_conv2d_1_2_Relu0_scratch0_array, NULL)

/* Tensor #4 */
AI_TENSOR_OBJ_DECLARE(
  functional_1_conv2d_1_2_Relu0_scratch1, AI_STATIC,
  4, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 16, 2), AI_STRIDE_INIT(4, 1, 1, 32, 512),
  1, &functional_1_conv2d_1_2_Relu0_scratch1_array, &functional_1_conv2d_1_2_Relu0_scratch1_array_intq)

/* Tensor #5 */
AI_TENSOR_OBJ_DECLARE(
  functional_1_conv2d_1_2_Relu0_weights, AI_STATIC,
  5, 0x1,
  AI_SHAPE_INIT(4, 16, 3, 3, 32), AI_STRIDE_INIT(4, 1, 16, 512, 1536),
  1, &functional_1_conv2d_1_2_Relu0_weights_array, &functional_1_conv2d_1_2_Relu0_weights_array_intq)

/* Tensor #6 */
AI_TENSOR_OBJ_DECLARE(
  functional_1_conv2d_1_Relu0_bias, AI_STATIC,
  6, 0x0,
  AI_SHAPE_INIT(4, 1, 16, 1, 1), AI_STRIDE_INIT(4, 4, 4, 64, 64),
  1, &functional_1_conv2d_1_Relu0_bias_array, NULL)

/* Tensor #7 */
AI_TENSOR_OBJ_DECLARE(
  functional_1_conv2d_1_Relu0_output, AI_STATIC,
  7, 0x1,
  AI_SHAPE_INIT(4, 1, 16, 16, 16), AI_STRIDE_INIT(4, 1, 1, 16, 256),
  1, &functional_1_conv2d_1_Relu0_output_array, &functional_1_conv2d_1_Relu0_output_array_intq)

/* Tensor #8 */
AI_TENSOR_OBJ_DECLARE(
  functional_1_conv2d_1_Relu0_scratch0, AI_STATIC,
  8, 0x0,
  AI_SHAPE_INIT(4, 1, 256, 1, 1), AI_STRIDE_INIT(4, 1, 1, 256, 256),
  1, &functional_1_conv2d_1_Relu0_scratch0_array, NULL)

/* Tensor #9 */
AI_TENSOR_OBJ_DECLARE(
  functional_1_conv2d_1_Relu0_scratch1, AI_STATIC,
  9, 0x1,
  AI_SHAPE_INIT(4, 1, 16, 32, 2), AI_STRIDE_INIT(4, 1, 1, 16, 512),
  1, &functional_1_conv2d_1_Relu0_scratch1_array, &functional_1_conv2d_1_Relu0_scratch1_array_intq)

/* Tensor #10 */
AI_TENSOR_OBJ_DECLARE(
  functional_1_conv2d_1_Relu0_weights, AI_STATIC,
  10, 0x1,
  AI_SHAPE_INIT(4, 3, 3, 3, 16), AI_STRIDE_INIT(4, 1, 3, 48, 144),
  1, &functional_1_conv2d_1_Relu0_weights_array, &functional_1_conv2d_1_Relu0_weights_array_intq)

/* Tensor #11 */
AI_TENSOR_OBJ_DECLARE(
  functional_1_conv2d_2_1_Relu0_bias, AI_STATIC,
  11, 0x0,
  AI_SHAPE_INIT(4, 1, 64, 1, 1), AI_STRIDE_INIT(4, 4, 4, 256, 256),
  1, &functional_1_conv2d_2_1_Relu0_bias_array, NULL)

/* Tensor #12 */
AI_TENSOR_OBJ_DECLARE(
  functional_1_conv2d_2_1_Relu0_output, AI_STATIC,
  12, 0x1,
  AI_SHAPE_INIT(4, 1, 64, 8, 8), AI_STRIDE_INIT(4, 1, 1, 64, 512),
  1, &functional_1_conv2d_2_1_Relu0_output_array, &functional_1_conv2d_2_1_Relu0_output_array_intq)

/* Tensor #13 */
AI_TENSOR_OBJ_DECLARE(
  functional_1_conv2d_2_1_Relu0_pad_before_output, AI_STATIC,
  13, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 10, 10), AI_STRIDE_INIT(4, 1, 1, 32, 320),
  1, &functional_1_conv2d_2_1_Relu0_pad_before_output_array, &functional_1_conv2d_2_1_Relu0_pad_before_output_array_intq)

/* Tensor #14 */
AI_TENSOR_OBJ_DECLARE(
  functional_1_conv2d_2_1_Relu0_scratch0, AI_STATIC,
  14, 0x0,
  AI_SHAPE_INIT(4, 1, 1664, 1, 1), AI_STRIDE_INIT(4, 1, 1, 1664, 1664),
  1, &functional_1_conv2d_2_1_Relu0_scratch0_array, NULL)

/* Tensor #15 */
AI_TENSOR_OBJ_DECLARE(
  functional_1_conv2d_2_1_Relu0_weights, AI_STATIC,
  15, 0x1,
  AI_SHAPE_INIT(4, 32, 3, 3, 64), AI_STRIDE_INIT(4, 1, 32, 2048, 6144),
  1, &functional_1_conv2d_2_1_Relu0_weights_array, &functional_1_conv2d_2_1_Relu0_weights_array_intq)

/* Tensor #16 */
AI_TENSOR_OBJ_DECLARE(
  functional_1_dense_1_Relu0_bias, AI_STATIC,
  16, 0x0,
  AI_SHAPE_INIT(4, 1, 64, 1, 1), AI_STRIDE_INIT(4, 4, 4, 256, 256),
  1, &functional_1_dense_1_Relu0_bias_array, NULL)

/* Tensor #17 */
AI_TENSOR_OBJ_DECLARE(
  functional_1_dense_1_Relu0_output, AI_STATIC,
  17, 0x1,
  AI_SHAPE_INIT(4, 1, 64, 1, 1), AI_STRIDE_INIT(4, 1, 1, 64, 64),
  1, &functional_1_dense_1_Relu0_output_array, &functional_1_dense_1_Relu0_output_array_intq)

/* Tensor #18 */
AI_TENSOR_OBJ_DECLARE(
  functional_1_dense_1_Relu0_scratch0, AI_STATIC,
  18, 0x0,
  AI_SHAPE_INIT(4, 1, 384, 1, 1), AI_STRIDE_INIT(4, 2, 2, 768, 768),
  1, &functional_1_dense_1_Relu0_scratch0_array, NULL)

/* Tensor #19 */
AI_TENSOR_OBJ_DECLARE(
  functional_1_dense_1_Relu0_weights, AI_STATIC,
  19, 0x1,
  AI_SHAPE_INIT(4, 64, 64, 1, 1), AI_STRIDE_INIT(4, 1, 64, 4096, 4096),
  1, &functional_1_dense_1_Relu0_weights_array, &functional_1_dense_1_Relu0_weights_array_intq)

/* Tensor #20 */
AI_TENSOR_OBJ_DECLARE(
  functional_1_global_average_pooling2d_1_Mean0_output, AI_STATIC,
  20, 0x1,
  AI_SHAPE_INIT(4, 1, 64, 1, 1), AI_STRIDE_INIT(4, 1, 1, 64, 64),
  1, &functional_1_global_average_pooling2d_1_Mean0_output_array, &functional_1_global_average_pooling2d_1_Mean0_output_array_intq)

/* Tensor #21 */
AI_TENSOR_OBJ_DECLARE(
  functional_1_output_1_BiasAdd0_0_conversion_output, AI_STATIC,
  21, 0x0,
  AI_SHAPE_INIT(4, 1, 10, 1, 1), AI_STRIDE_INIT(4, 4, 4, 40, 40),
  1, &functional_1_output_1_BiasAdd0_0_conversion_output_array, NULL)

/* Tensor #22 */
AI_TENSOR_OBJ_DECLARE(
  functional_1_output_1_BiasAdd0_bias, AI_STATIC,
  22, 0x0,
  AI_SHAPE_INIT(4, 1, 10, 1, 1), AI_STRIDE_INIT(4, 4, 4, 40, 40),
  1, &functional_1_output_1_BiasAdd0_bias_array, NULL)

/* Tensor #23 */
AI_TENSOR_OBJ_DECLARE(
  functional_1_output_1_BiasAdd0_output, AI_STATIC,
  23, 0x1,
  AI_SHAPE_INIT(4, 1, 10, 1, 1), AI_STRIDE_INIT(4, 1, 1, 10, 10),
  1, &functional_1_output_1_BiasAdd0_output_array, &functional_1_output_1_BiasAdd0_output_array_intq)

/* Tensor #24 */
AI_TENSOR_OBJ_DECLARE(
  functional_1_output_1_BiasAdd0_scratch0, AI_STATIC,
  24, 0x0,
  AI_SHAPE_INIT(4, 1, 60, 1, 1), AI_STRIDE_INIT(4, 2, 2, 120, 120),
  1, &functional_1_output_1_BiasAdd0_scratch0_array, NULL)

/* Tensor #25 */
AI_TENSOR_OBJ_DECLARE(
  functional_1_output_1_BiasAdd0_weights, AI_STATIC,
  25, 0x1,
  AI_SHAPE_INIT(4, 64, 10, 1, 1), AI_STRIDE_INIT(4, 1, 64, 640, 640),
  1, &functional_1_output_1_BiasAdd0_weights_array, &functional_1_output_1_BiasAdd0_weights_array_intq)

/* Tensor #26 */
AI_TENSOR_OBJ_DECLARE(
  input_output, AI_STATIC,
  26, 0x1,
  AI_SHAPE_INIT(4, 1, 3, 32, 32), AI_STRIDE_INIT(4, 1, 1, 3, 96),
  1, &input_output_array, &input_output_array_intq)

/* Tensor #27 */
AI_TENSOR_OBJ_DECLARE(
  output_QuantizeLinear_Input_0_conversion_output, AI_STATIC,
  27, 0x1,
  AI_SHAPE_INIT(4, 1, 10, 1, 1), AI_STRIDE_INIT(4, 1, 1, 10, 10),
  1, &output_QuantizeLinear_Input_0_conversion_output_array, &output_QuantizeLinear_Input_0_conversion_output_array_intq)

/* Tensor #28 */
AI_TENSOR_OBJ_DECLARE(
  output_QuantizeLinear_Input_output, AI_STATIC,
  28, 0x0,
  AI_SHAPE_INIT(4, 1, 10, 1, 1), AI_STRIDE_INIT(4, 4, 4, 40, 40),
  1, &output_QuantizeLinear_Input_output_array, NULL)



/**  Layer declarations section  **********************************************/


AI_TENSOR_CHAIN_OBJ_DECLARE(
  output_QuantizeLinear_Input_0_conversion_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &output_QuantizeLinear_Input_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &output_QuantizeLinear_Input_0_conversion_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  output_QuantizeLinear_Input_0_conversion_layer, 41,
  NL_TYPE, 0x0, NULL,
  nl, node_convert,
  &output_QuantizeLinear_Input_0_conversion_chain,
  NULL, &output_QuantizeLinear_Input_0_conversion_layer, AI_STATIC, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  output_QuantizeLinear_Input_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &functional_1_output_1_BiasAdd0_0_conversion_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &output_QuantizeLinear_Input_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  output_QuantizeLinear_Input_layer, 41,
  SM_TYPE, 0x0, NULL,
  sm, forward_sm,
  &output_QuantizeLinear_Input_chain,
  NULL, &output_QuantizeLinear_Input_0_conversion_layer, AI_STATIC, 
  .nl_params = NULL, 
  .axis = AI_SHAPE_CHANNEL, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  functional_1_output_1_BiasAdd0_0_conversion_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &functional_1_output_1_BiasAdd0_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &functional_1_output_1_BiasAdd0_0_conversion_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  functional_1_output_1_BiasAdd0_0_conversion_layer, 38,
  NL_TYPE, 0x0, NULL,
  nl, node_convert,
  &functional_1_output_1_BiasAdd0_0_conversion_chain,
  NULL, &output_QuantizeLinear_Input_layer, AI_STATIC, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  functional_1_output_1_BiasAdd0_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &functional_1_dense_1_Relu0_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &functional_1_output_1_BiasAdd0_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &functional_1_output_1_BiasAdd0_weights, &functional_1_output_1_BiasAdd0_bias),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &functional_1_output_1_BiasAdd0_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  functional_1_output_1_BiasAdd0_layer, 38,
  DENSE_TYPE, 0x0, NULL,
  dense, forward_dense_integer_SSSA_ch,
  &functional_1_output_1_BiasAdd0_chain,
  NULL, &functional_1_output_1_BiasAdd0_0_conversion_layer, AI_STATIC, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  functional_1_dense_1_Relu0_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &functional_1_global_average_pooling2d_1_Mean0_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &functional_1_dense_1_Relu0_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &functional_1_dense_1_Relu0_weights, &functional_1_dense_1_Relu0_bias),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &functional_1_dense_1_Relu0_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  functional_1_dense_1_Relu0_layer, 35,
  DENSE_TYPE, 0x0, NULL,
  dense, forward_dense_integer_SSSA_ch,
  &functional_1_dense_1_Relu0_chain,
  NULL, &functional_1_output_1_BiasAdd0_layer, AI_STATIC, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  functional_1_global_average_pooling2d_1_Mean0_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &functional_1_conv2d_2_1_Relu0_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &functional_1_global_average_pooling2d_1_Mean0_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  functional_1_global_average_pooling2d_1_Mean0_layer, 29,
  POOL_TYPE, 0x0, NULL,
  pool, forward_ap_integer_INT8,
  &functional_1_global_average_pooling2d_1_Mean0_chain,
  NULL, &functional_1_dense_1_Relu0_layer, AI_STATIC, 
  .pool_size = AI_SHAPE_2D_INIT(8, 8), 
  .pool_stride = AI_SHAPE_2D_INIT(8, 8), 
  .pool_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  functional_1_conv2d_2_1_Relu0_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &functional_1_conv2d_2_1_Relu0_pad_before_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &functional_1_conv2d_2_1_Relu0_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &functional_1_conv2d_2_1_Relu0_weights, &functional_1_conv2d_2_1_Relu0_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &functional_1_conv2d_2_1_Relu0_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  functional_1_conv2d_2_1_Relu0_layer, 26,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_conv2d_deep_3x3_sssa8_ch,
  &functional_1_conv2d_2_1_Relu0_chain,
  NULL, &functional_1_global_average_pooling2d_1_Mean0_layer, AI_STATIC, 
  .groups = 1, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)


AI_STATIC_CONST ai_i8 functional_1_conv2d_2_1_Relu0_pad_before_value_data[] = { -128 };
AI_ARRAY_OBJ_DECLARE(
    functional_1_conv2d_2_1_Relu0_pad_before_value, AI_ARRAY_FORMAT_S8,
    functional_1_conv2d_2_1_Relu0_pad_before_value_data, functional_1_conv2d_2_1_Relu0_pad_before_value_data, 1, AI_STATIC_CONST)
AI_TENSOR_CHAIN_OBJ_DECLARE(
  functional_1_conv2d_2_1_Relu0_pad_before_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &functional_1_conv2d_1_2_Relu0_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &functional_1_conv2d_2_1_Relu0_pad_before_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  functional_1_conv2d_2_1_Relu0_pad_before_layer, 26,
  PAD_TYPE, 0x0, NULL,
  pad, forward_pad,
  &functional_1_conv2d_2_1_Relu0_pad_before_chain,
  NULL, &functional_1_conv2d_2_1_Relu0_layer, AI_STATIC, 
  .value = &functional_1_conv2d_2_1_Relu0_pad_before_value, 
  .mode = AI_PAD_CONSTANT, 
  .pads = AI_SHAPE_INIT(4, 1, 1, 1, 1), 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  functional_1_conv2d_1_2_Relu0_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &functional_1_conv2d_1_2_Relu0_pad_before_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &functional_1_conv2d_1_2_Relu0_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &functional_1_conv2d_1_2_Relu0_weights, &functional_1_conv2d_1_2_Relu0_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &functional_1_conv2d_1_2_Relu0_scratch0, &functional_1_conv2d_1_2_Relu0_scratch1)
)

AI_LAYER_OBJ_DECLARE(
  functional_1_conv2d_1_2_Relu0_layer, 23,
  OPTIMIZED_CONV2D_TYPE, 0x0, NULL,
  conv2d_nl_pool,  forward_conv2d_deep_3x3_sssa8_ch_nl_pool,
  &functional_1_conv2d_1_2_Relu0_chain,
  NULL, &functional_1_conv2d_2_1_Relu0_pad_before_layer, AI_STATIC, 
  .groups = 1, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .pool_size = AI_SHAPE_2D_INIT(2, 2), 
  .pool_stride = AI_SHAPE_2D_INIT(2, 2), 
  .pool_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .pool_func = AI_HANDLE_PTR(pool_func_mp_array_integer_INT8), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)


AI_STATIC_CONST ai_i8 functional_1_conv2d_1_2_Relu0_pad_before_value_data[] = { -128 };
AI_ARRAY_OBJ_DECLARE(
    functional_1_conv2d_1_2_Relu0_pad_before_value, AI_ARRAY_FORMAT_S8,
    functional_1_conv2d_1_2_Relu0_pad_before_value_data, functional_1_conv2d_1_2_Relu0_pad_before_value_data, 1, AI_STATIC_CONST)
AI_TENSOR_CHAIN_OBJ_DECLARE(
  functional_1_conv2d_1_2_Relu0_pad_before_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &functional_1_conv2d_1_Relu0_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &functional_1_conv2d_1_2_Relu0_pad_before_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  functional_1_conv2d_1_2_Relu0_pad_before_layer, 20,
  PAD_TYPE, 0x0, NULL,
  pad, forward_pad,
  &functional_1_conv2d_1_2_Relu0_pad_before_chain,
  NULL, &functional_1_conv2d_1_2_Relu0_layer, AI_STATIC, 
  .value = &functional_1_conv2d_1_2_Relu0_pad_before_value, 
  .mode = AI_PAD_CONSTANT, 
  .pads = AI_SHAPE_INIT(4, 1, 1, 1, 1), 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  functional_1_conv2d_1_Relu0_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &input_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &functional_1_conv2d_1_Relu0_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &functional_1_conv2d_1_Relu0_weights, &functional_1_conv2d_1_Relu0_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &functional_1_conv2d_1_Relu0_scratch0, &functional_1_conv2d_1_Relu0_scratch1)
)

AI_LAYER_OBJ_DECLARE(
  functional_1_conv2d_1_Relu0_layer, 17,
  OPTIMIZED_CONV2D_TYPE, 0x0, NULL,
  conv2d_nl_pool, forward_conv2d_sssa8_ch_nl_pool,
  &functional_1_conv2d_1_Relu0_chain,
  NULL, &functional_1_conv2d_1_2_Relu0_pad_before_layer, AI_STATIC, 
  .groups = 1, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 1, 1, 1, 1), 
  .pool_size = AI_SHAPE_2D_INIT(2, 2), 
  .pool_stride = AI_SHAPE_2D_INIT(2, 2), 
  .pool_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .pool_func = AI_HANDLE_PTR(pool_func_mp_array_integer_INT8), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_SAME, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)


#if (AI_TOOLS_API_VERSION < AI_TOOLS_API_VERSION_1_5)

AI_NETWORK_OBJ_DECLARE(
  AI_NET_OBJ_INSTANCE, AI_STATIC,
  AI_BUFFER_INIT(AI_FLAG_NONE,  AI_BUFFER_FORMAT_U8,
    AI_BUFFER_SHAPE_INIT(AI_SHAPE_BCWH, 4, 1, 28952, 1, 1),
    28952, NULL, NULL),
  AI_BUFFER_INIT(AI_FLAG_NONE,  AI_BUFFER_FORMAT_U8,
    AI_BUFFER_SHAPE_INIT(AI_SHAPE_BCWH, 4, 1, 7844, 1, 1),
    7844, NULL, NULL),
  AI_TENSOR_LIST_IO_OBJ_INIT(AI_FLAG_NONE, AI_NETWORK_IN_NUM, &input_output),
  AI_TENSOR_LIST_IO_OBJ_INIT(AI_FLAG_NONE, AI_NETWORK_OUT_NUM, &output_QuantizeLinear_Input_0_conversion_output),
  &functional_1_conv2d_1_Relu0_layer, 0x31383261, NULL)

#else

AI_NETWORK_OBJ_DECLARE(
  AI_NET_OBJ_INSTANCE, AI_STATIC,
  AI_BUFFER_ARRAY_OBJ_INIT_STATIC(
  	AI_FLAG_NONE, 1,
    AI_BUFFER_INIT(AI_FLAG_NONE,  AI_BUFFER_FORMAT_U8,
      AI_BUFFER_SHAPE_INIT(AI_SHAPE_BCWH, 4, 1, 28952, 1, 1),
      28952, NULL, NULL)
  ),
  AI_BUFFER_ARRAY_OBJ_INIT_STATIC(
  	AI_FLAG_NONE, 1,
    AI_BUFFER_INIT(AI_FLAG_NONE,  AI_BUFFER_FORMAT_U8,
      AI_BUFFER_SHAPE_INIT(AI_SHAPE_BCWH, 4, 1, 7844, 1, 1),
      7844, NULL, NULL)
  ),
  AI_TENSOR_LIST_IO_OBJ_INIT(AI_FLAG_NONE, AI_NETWORK_IN_NUM, &input_output),
  AI_TENSOR_LIST_IO_OBJ_INIT(AI_FLAG_NONE, AI_NETWORK_OUT_NUM, &output_QuantizeLinear_Input_0_conversion_output),
  &functional_1_conv2d_1_Relu0_layer, 0x31383261, NULL)

#endif	/*(AI_TOOLS_API_VERSION < AI_TOOLS_API_VERSION_1_5)*/



/******************************************************************************/
AI_DECLARE_STATIC
ai_bool network_configure_activations(
  ai_network* net_ctx, const ai_network_params* params)
{
  AI_ASSERT(net_ctx)

  if (ai_platform_get_activations_map(g_network_activations_map, 1, params)) {
    /* Updating activations (byte) offsets */
    
    functional_1_conv2d_1_Relu0_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 0);
    functional_1_conv2d_1_Relu0_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 0);
    functional_1_conv2d_1_Relu0_scratch1_array.data = AI_PTR(g_network_activations_map[0] + 256);
    functional_1_conv2d_1_Relu0_scratch1_array.data_start = AI_PTR(g_network_activations_map[0] + 256);
    functional_1_conv2d_1_2_Relu0_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 0);
    functional_1_conv2d_1_2_Relu0_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 0);
    functional_1_conv2d_1_2_Relu0_scratch1_array.data = AI_PTR(g_network_activations_map[0] + 832);
    functional_1_conv2d_1_2_Relu0_scratch1_array.data_start = AI_PTR(g_network_activations_map[0] + 832);
    functional_1_conv2d_2_1_Relu0_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 0);
    functional_1_conv2d_2_1_Relu0_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 0);
    functional_1_dense_1_Relu0_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 0);
    functional_1_dense_1_Relu0_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 0);
    functional_1_output_1_BiasAdd0_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 0);
    functional_1_output_1_BiasAdd0_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 0);
    input_output_array.data = AI_PTR(g_network_activations_map[0] + 4768);
    input_output_array.data_start = AI_PTR(g_network_activations_map[0] + 4768);
    functional_1_conv2d_1_Relu0_output_array.data = AI_PTR(g_network_activations_map[0] + 3200);
    functional_1_conv2d_1_Relu0_output_array.data_start = AI_PTR(g_network_activations_map[0] + 3200);
    functional_1_conv2d_1_2_Relu0_pad_before_output_array.data = AI_PTR(g_network_activations_map[0] + 2112);
    functional_1_conv2d_1_2_Relu0_pad_before_output_array.data_start = AI_PTR(g_network_activations_map[0] + 2112);
    functional_1_conv2d_1_2_Relu0_output_array.data = AI_PTR(g_network_activations_map[0] + 1856);
    functional_1_conv2d_1_2_Relu0_output_array.data_start = AI_PTR(g_network_activations_map[0] + 1856);
    functional_1_conv2d_2_1_Relu0_pad_before_output_array.data = AI_PTR(g_network_activations_map[0] + 3904);
    functional_1_conv2d_2_1_Relu0_pad_before_output_array.data_start = AI_PTR(g_network_activations_map[0] + 3904);
    functional_1_conv2d_2_1_Relu0_output_array.data = AI_PTR(g_network_activations_map[0] + 1856);
    functional_1_conv2d_2_1_Relu0_output_array.data_start = AI_PTR(g_network_activations_map[0] + 1856);
    functional_1_global_average_pooling2d_1_Mean0_output_array.data = AI_PTR(g_network_activations_map[0] + 5952);
    functional_1_global_average_pooling2d_1_Mean0_output_array.data_start = AI_PTR(g_network_activations_map[0] + 5952);
    functional_1_dense_1_Relu0_output_array.data = AI_PTR(g_network_activations_map[0] + 1856);
    functional_1_dense_1_Relu0_output_array.data_start = AI_PTR(g_network_activations_map[0] + 1856);
    functional_1_output_1_BiasAdd0_output_array.data = AI_PTR(g_network_activations_map[0] + 1920);
    functional_1_output_1_BiasAdd0_output_array.data_start = AI_PTR(g_network_activations_map[0] + 1920);
    functional_1_output_1_BiasAdd0_0_conversion_output_array.data = AI_PTR(g_network_activations_map[0] + 1856);
    functional_1_output_1_BiasAdd0_0_conversion_output_array.data_start = AI_PTR(g_network_activations_map[0] + 1856);
    output_QuantizeLinear_Input_output_array.data = AI_PTR(g_network_activations_map[0] + 1896);
    output_QuantizeLinear_Input_output_array.data_start = AI_PTR(g_network_activations_map[0] + 1896);
    output_QuantizeLinear_Input_0_conversion_output_array.data = AI_PTR(g_network_activations_map[0] + 1856);
    output_QuantizeLinear_Input_0_conversion_output_array.data_start = AI_PTR(g_network_activations_map[0] + 1856);
    return true;
  }
  AI_ERROR_TRAP(net_ctx, INIT_FAILED, NETWORK_ACTIVATIONS);
  return false;
}




/******************************************************************************/
AI_DECLARE_STATIC
ai_bool network_configure_weights(
  ai_network* net_ctx, const ai_network_params* params)
{
  AI_ASSERT(net_ctx)

  if (ai_platform_get_weights_map(g_network_weights_map, 1, params)) {
    /* Updating weights (byte) offsets */
    
    functional_1_conv2d_1_Relu0_weights_array.format |= AI_FMT_FLAG_CONST;
    functional_1_conv2d_1_Relu0_weights_array.data = AI_PTR(g_network_weights_map[0] + 0);
    functional_1_conv2d_1_Relu0_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 0);
    functional_1_conv2d_1_Relu0_bias_array.format |= AI_FMT_FLAG_CONST;
    functional_1_conv2d_1_Relu0_bias_array.data = AI_PTR(g_network_weights_map[0] + 432);
    functional_1_conv2d_1_Relu0_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 432);
    functional_1_conv2d_1_2_Relu0_weights_array.format |= AI_FMT_FLAG_CONST;
    functional_1_conv2d_1_2_Relu0_weights_array.data = AI_PTR(g_network_weights_map[0] + 496);
    functional_1_conv2d_1_2_Relu0_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 496);
    functional_1_conv2d_1_2_Relu0_bias_array.format |= AI_FMT_FLAG_CONST;
    functional_1_conv2d_1_2_Relu0_bias_array.data = AI_PTR(g_network_weights_map[0] + 5104);
    functional_1_conv2d_1_2_Relu0_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 5104);
    functional_1_conv2d_2_1_Relu0_weights_array.format |= AI_FMT_FLAG_CONST;
    functional_1_conv2d_2_1_Relu0_weights_array.data = AI_PTR(g_network_weights_map[0] + 5232);
    functional_1_conv2d_2_1_Relu0_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 5232);
    functional_1_conv2d_2_1_Relu0_bias_array.format |= AI_FMT_FLAG_CONST;
    functional_1_conv2d_2_1_Relu0_bias_array.data = AI_PTR(g_network_weights_map[0] + 23664);
    functional_1_conv2d_2_1_Relu0_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 23664);
    functional_1_dense_1_Relu0_weights_array.format |= AI_FMT_FLAG_CONST;
    functional_1_dense_1_Relu0_weights_array.data = AI_PTR(g_network_weights_map[0] + 23920);
    functional_1_dense_1_Relu0_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 23920);
    functional_1_dense_1_Relu0_bias_array.format |= AI_FMT_FLAG_CONST;
    functional_1_dense_1_Relu0_bias_array.data = AI_PTR(g_network_weights_map[0] + 28016);
    functional_1_dense_1_Relu0_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 28016);
    functional_1_output_1_BiasAdd0_weights_array.format |= AI_FMT_FLAG_CONST;
    functional_1_output_1_BiasAdd0_weights_array.data = AI_PTR(g_network_weights_map[0] + 28272);
    functional_1_output_1_BiasAdd0_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 28272);
    functional_1_output_1_BiasAdd0_bias_array.format |= AI_FMT_FLAG_CONST;
    functional_1_output_1_BiasAdd0_bias_array.data = AI_PTR(g_network_weights_map[0] + 28912);
    functional_1_output_1_BiasAdd0_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 28912);
    return true;
  }
  AI_ERROR_TRAP(net_ctx, INIT_FAILED, NETWORK_WEIGHTS);
  return false;
}


/**  PUBLIC APIs SECTION  *****************************************************/



AI_DEPRECATED
AI_API_ENTRY
ai_bool ai_network_get_info(
  ai_handle network, ai_network_report* report)
{
  ai_network* net_ctx = AI_NETWORK_ACQUIRE_CTX(network);

  if (report && net_ctx)
  {
    ai_network_report r = {
      .model_name        = AI_NETWORK_MODEL_NAME,
      .model_signature   = AI_NETWORK_MODEL_SIGNATURE,
      .model_datetime    = AI_TOOLS_DATE_TIME,
      
      .compile_datetime  = AI_TOOLS_COMPILE_TIME,
      
      .runtime_revision  = ai_platform_runtime_get_revision(),
      .runtime_version   = ai_platform_runtime_get_version(),

      .tool_revision     = AI_TOOLS_REVISION_ID,
      .tool_version      = {AI_TOOLS_VERSION_MAJOR, AI_TOOLS_VERSION_MINOR,
                            AI_TOOLS_VERSION_MICRO, 0x0},
      .tool_api_version  = AI_STRUCT_INIT,

      .api_version            = ai_platform_api_get_version(),
      .interface_api_version  = ai_platform_interface_api_get_version(),
      
      .n_macc            = 2835448,
      .n_inputs          = 0,
      .inputs            = NULL,
      .n_outputs         = 0,
      .outputs           = NULL,
      .params            = AI_STRUCT_INIT,
      .activations       = AI_STRUCT_INIT,
      .n_nodes           = 0,
      .signature         = 0x31383261,
    };

    if (!ai_platform_api_get_network_report(network, &r)) return false;

    *report = r;
    return true;
  }
  return false;
}



AI_API_ENTRY
ai_bool ai_network_get_report(
  ai_handle network, ai_network_report* report)
{
  ai_network* net_ctx = AI_NETWORK_ACQUIRE_CTX(network);

  if (report && net_ctx)
  {
    ai_network_report r = {
      .model_name        = AI_NETWORK_MODEL_NAME,
      .model_signature   = AI_NETWORK_MODEL_SIGNATURE,
      .model_datetime    = AI_TOOLS_DATE_TIME,
      
      .compile_datetime  = AI_TOOLS_COMPILE_TIME,
      
      .runtime_revision  = ai_platform_runtime_get_revision(),
      .runtime_version   = ai_platform_runtime_get_version(),

      .tool_revision     = AI_TOOLS_REVISION_ID,
      .tool_version      = {AI_TOOLS_VERSION_MAJOR, AI_TOOLS_VERSION_MINOR,
                            AI_TOOLS_VERSION_MICRO, 0x0},
      .tool_api_version  = AI_STRUCT_INIT,

      .api_version            = ai_platform_api_get_version(),
      .interface_api_version  = ai_platform_interface_api_get_version(),
      
      .n_macc            = 2835448,
      .n_inputs          = 0,
      .inputs            = NULL,
      .n_outputs         = 0,
      .outputs           = NULL,
      .map_signature     = AI_MAGIC_SIGNATURE,
      .map_weights       = AI_STRUCT_INIT,
      .map_activations   = AI_STRUCT_INIT,
      .n_nodes           = 0,
      .signature         = 0x31383261,
    };

    if (!ai_platform_api_get_network_report(network, &r)) return false;

    *report = r;
    return true;
  }
  return false;
}


AI_API_ENTRY
ai_error ai_network_get_error(ai_handle network)
{
  return ai_platform_network_get_error(network);
}


AI_API_ENTRY
ai_error ai_network_create(
  ai_handle* network, const ai_buffer* network_config)
{
  return ai_platform_network_create(
    network, network_config, 
    AI_CONTEXT_OBJ(&AI_NET_OBJ_INSTANCE),
    AI_TOOLS_API_VERSION_MAJOR, AI_TOOLS_API_VERSION_MINOR, AI_TOOLS_API_VERSION_MICRO);
}


AI_API_ENTRY
ai_error ai_network_create_and_init(
  ai_handle* network, const ai_handle activations[], const ai_handle weights[])
{
  ai_error err;
  ai_network_params params;

  err = ai_network_create(network, AI_NETWORK_DATA_CONFIG);
  if (err.type != AI_ERROR_NONE) {
    return err;
  }
  
  if (ai_network_data_params_get(&params) != true) {
    err = ai_network_get_error(*network);
    return err;
  }
#if defined(AI_NETWORK_DATA_ACTIVATIONS_COUNT)
  /* set the addresses of the activations buffers */
  for (ai_u16 idx=0; activations && idx<params.map_activations.size; idx++) {
    AI_BUFFER_ARRAY_ITEM_SET_ADDRESS(&params.map_activations, idx, activations[idx]);
  }
#endif
#if defined(AI_NETWORK_DATA_WEIGHTS_COUNT)
  /* set the addresses of the weight buffers */
  for (ai_u16 idx=0; weights && idx<params.map_weights.size; idx++) {
    AI_BUFFER_ARRAY_ITEM_SET_ADDRESS(&params.map_weights, idx, weights[idx]);
  }
#endif
  if (ai_network_init(*network, &params) != true) {
    err = ai_network_get_error(*network);
  }
  return err;
}


AI_API_ENTRY
ai_buffer* ai_network_inputs_get(ai_handle network, ai_u16 *n_buffer)
{
  if (network == AI_HANDLE_NULL) {
    network = (ai_handle)&AI_NET_OBJ_INSTANCE;
    AI_NETWORK_OBJ(network)->magic = AI_MAGIC_CONTEXT_TOKEN;
  }
  return ai_platform_inputs_get(network, n_buffer);
}


AI_API_ENTRY
ai_buffer* ai_network_outputs_get(ai_handle network, ai_u16 *n_buffer)
{
  if (network == AI_HANDLE_NULL) {
    network = (ai_handle)&AI_NET_OBJ_INSTANCE;
    AI_NETWORK_OBJ(network)->magic = AI_MAGIC_CONTEXT_TOKEN;
  }
  return ai_platform_outputs_get(network, n_buffer);
}


AI_API_ENTRY
ai_handle ai_network_destroy(ai_handle network)
{
  return ai_platform_network_destroy(network);
}


AI_API_ENTRY
ai_bool ai_network_init(
  ai_handle network, const ai_network_params* params)
{
  ai_network* net_ctx = AI_NETWORK_OBJ(ai_platform_network_init(network, params));
  ai_bool ok = true;

  if (!net_ctx) return false;
  ok &= network_configure_weights(net_ctx, params);
  ok &= network_configure_activations(net_ctx, params);

  ok &= ai_platform_network_post_init(network);

  return ok;
}


AI_API_ENTRY
ai_i32 ai_network_run(
  ai_handle network, const ai_buffer* input, ai_buffer* output)
{
  return ai_platform_network_process(network, input, output);
}


AI_API_ENTRY
ai_i32 ai_network_forward(ai_handle network, const ai_buffer* input)
{
  return ai_platform_network_process(network, input, NULL);
}



#undef AI_NETWORK_MODEL_SIGNATURE
#undef AI_NET_OBJ_INSTANCE
#undef AI_TOOLS_DATE_TIME
#undef AI_TOOLS_COMPILE_TIME

