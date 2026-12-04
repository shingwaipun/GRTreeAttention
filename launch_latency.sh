#!/bin/bash
set -euo pipefail

# Latency/profiling launcher for the optimized Ascend TreeAttention path.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON_CMD=${PYTHON_CMD:-"python3"}
PYTHON_SCRIPT=${PYTHON_SCRIPT:-"${SCRIPT_DIR}/treeattention.py"}

# Replace this placeholder with the absolute path to your local model directory.
BASE_MODEL=${BASE_MODEL:-"/absolute/path/to/model"}
DTYPE=${DTYPE:-"auto"}
BEAM_WIDTH=${BEAM_WIDTH:-512}
MAX_TOKENS=${MAX_TOKENS:-3}
SID_RESTRICTED_DECODE=${SID_RESTRICTED_DECODE:-"true"}
PRINT_TOP_5=${PRINT_TOP_5:-"false"}
BUCKET_LENGTHS=${BUCKET_LENGTHS:-"1024"}
PROFILE_OUTPUT_DIR=${PROFILE_OUTPUT_DIR:-"${SCRIPT_DIR}/profile_trace"}

if [ -z "${PROMPT:-}" ]; then
    PROMPT="你是一个智能跨域推荐助手，能够根据用户观看的视频内容和历史购物行为，预测用户接下来可能点击的商品。用户长时间观看的视频：<|sid_begin|><s_a_4212><s_b_3461><s_c_846><|sid_end|><|sid_begin|><s_a_4212><s_b_3461><s_c_846><|sid_end|><|sid_begin|><s_a_4212><s_b_3461><s_c_846><|sid_end|><|sid_begin|><s_a_4212><s_b_3461><s_c_846><|sid_end|><|sid_begin|><s_a_4212><s_b_3461><s_c_846><|sid_end|><|sid_begin|><s_a_4212><s_b_3461><s_c_846><|sid_end|><|sid_begin|><s_a_3269><s_b_1160><s_c_6597><|sid_end|><|sid_begin|><s_a_2529><s_b_1202><s_c_149><|sid_end|><|sid_begin|><s_a_8026><s_b_3010><s_c_2485><|sid_end|><|sid_begin|><s_a_525><s_b_4751><s_c_66><|sid_end|><|sid_begin|><s_a_419><s_b_1023><s_c_4434><|sid_end|><|sid_begin|><s_a_275><s_b_4307><s_c_468><|sid_end|><|sid_begin|><s_a_5773><s_b_7372><s_c_1319><|sid_end|><|sid_begin|><s_a_6561><s_b_1434><s_c_8135><|sid_end|><|sid_begin|><s_a_2965><s_b_5724><s_c_8119><|sid_end|><|sid_begin|><s_a_5323><s_b_4939><s_c_1161><|sid_end|><|sid_begin|><s_a_8175><s_b_5022><s_c_1074><|sid_end|><|sid_begin|><s_a_7506><s_b_1592><s_c_819><|sid_end|><|sid_begin|><s_a_508><s_b_27><s_c_6644><|sid_end|><|sid_begin|><s_a_6460><s_b_2223><s_c_7940><|sid_end|><|sid_begin|><s_a_2614><s_b_306><s_c_586><|sid_end|><|sid_begin|><s_a_5462><s_b_5006><s_c_4065><|sid_end|><|sid_begin|><s_a_2893><s_b_2831><s_c_20><|sid_end|><|sid_begin|><s_a_2923><s_b_3020><s_c_2417><|sid_end|><|sid_begin|><s_a_2570><s_b_7746><s_c_5018><|sid_end|><|sid_begin|><s_a_1608><s_b_7086><s_c_4321><|sid_end|><|sid_begin|><s_a_4789><s_b_7597><s_c_1846><|sid_end|><|sid_begin|><s_a_3606><s_b_2621><s_c_7358><|sid_end|><|sid_begin|><s_a_1303><s_b_7657><s_c_3745><|sid_end|><|sid_begin|><s_a_6378><s_b_2539><s_c_1647><|sid_end|><|sid_begin|><s_a_1973><s_b_5955><s_c_4152><|sid_end|><|sid_begin|><s_a_5325><s_b_2223><s_c_2690><|sid_end|><|sid_begin|><s_a_3204><s_b_4804><s_c_238><|sid_end|><|sid_begin|><s_a_1244><s_b_2319><s_c_8032><|sid_end|><|sid_begin|><s_a_2614><s_b_2785><s_c_384><|sid_end|><|sid_begin|><s_a_3828><s_b_376><s_c_1274><|sid_end|><|sid_begin|><s_a_5578><s_b_1812><s_c_4130><|sid_end|><|sid_begin|><s_a_2687><s_b_3075><s_c_3285><|sid_end|><|sid_begin|><s_a_3449><s_b_580><s_c_2679><|sid_end|><|sid_begin|><s_a_4493><s_b_4960><s_c_1376><|sid_end|><|sid_begin|><s_a_7271><s_b_55><s_c_5111><|sid_end|><|sid_begin|><s_a_7140><s_b_7729><s_c_2989><|sid_end|><|sid_begin|><s_a_6564><s_b_2671><s_c_1607><|sid_end|><|sid_begin|><s_a_1406><s_b_55><s_c_7786><|sid_end|><|sid_begin|><s_a_7159><s_b_3339><s_c_4635><|sid_end|><|sid_begin|><s_a_7910><s_b_2707><s_c_2009><|sid_end|><|sid_begin|><s_a_7210><s_b_4958><s_c_7433><|sid_end|><|sid_begin|><s_a_1965><s_b_2707><s_c_5037><|sid_end|><|sid_begin|><s_a_1791><s_b_5801><s_c_6422><|sid_end|><|sid_begin|><s_a_1969><s_b_4282><s_c_6510><|sid_end|><|sid_begin|><s_a_382><s_b_6975><s_c_7015><|sid_end|><|sid_begin|><s_a_758><s_b_6886><s_c_3357><|sid_end|><|sid_begin|><s_a_452><s_b_3190><s_c_6445><|sid_end|><|sid_begin|><s_a_6680><s_b_5050><s_c_3585><|sid_end|><|sid_begin|><s_a_3419><s_b_8188><s_c_1635><|sid_end|><|sid_begin|><s_a_1023><s_b_6474><s_c_7624><|sid_end|><|sid_begin|><s_a_5615><s_b_2405><s_c_7602><|sid_end|><|sid_begin|><s_a_137><s_b_1689><s_c_6954><|sid_end|><|sid_begin|><s_a_6785><s_b_1833><s_c_7445><|sid_end|><|sid_begin|><s_a_4651><s_b_8125><s_c_6878><|sid_end|><|sid_begin|><s_a_3920><s_b_2707><s_c_1267><|sid_end|><|sid_begin|><s_a_2122><s_b_7467><s_c_2198><|sid_end|><|sid_begin|><s_a_5838><s_b_2406><s_c_538><|sid_end|><|sid_begin|><s_a_2909><s_b_8048><s_c_7975><|sid_end|><|sid_begin|><s_a_4616><s_b_6376><s_c_1257><|sid_end|><|sid_begin|><s_a_4448><s_b_6601><s_c_28><|sid_end|><|sid_begin|><s_a_6610><s_b_6601><s_c_199><|sid_end|><|sid_begin|><s_a_1973><s_b_6601><s_c_199><|sid_end|><|sid_begin|><s_a_5012><s_b_2761><s_c_3396><|sid_end|><|sid_begin|><s_a_94><s_b_6707><s_c_476><|sid_end|><|sid_begin|><s_a_4611><s_b_6261><s_c_3394><|sid_end|><|sid_begin|><s_a_5323><s_b_2761><s_c_6555><|sid_end|><|sid_begin|><s_a_5227><s_b_549><s_c_5817><|sid_end|><|sid_begin|><s_a_3560><s_b_2796><s_c_7207><|sid_end|><|sid_begin|><s_a_4787><s_b_3934><s_c_6139><|sid_end|><|sid_begin|><s_a_6610><s_b_6601><s_c_4430><|sid_end|><|sid_begin|><s_a_895><s_b_5615><s_c_2739><|sid_end|><|sid_begin|><s_a_3609><s_b_3180><s_c_5510><|sid_end|><|sid_begin|><s_a_5098><s_b_454><s_c_5656><|sid_end|><|sid_begin|><s_a_1586><s_b_3539><s_c_3653><|sid_end|><|sid_begin|><s_a_5788><s_b_97><s_c_3969><|sid_end|><|sid_begin|><s_a_6118><s_b_5168><s_c_96><|sid_end|><|sid_begin|><s_a_565><s_b_4510><s_c_6763><|sid_end|><|sid_begin|><s_a_7652><s_b_611><s_c_470><|sid_end|><|sid_begin|><s_a_4651><s_b_1621><s_c_3504><|sid_end|><|sid_begin|><s_a_3174><s_b_5808><s_c_6693><|sid_end|><|sid_begin|><s_a_7290><s_b_4261><s_c_4526><|sid_end|><|sid_begin|><s_a_2337><s_b_238><s_c_424><|sid_end|><|sid_begin|><s_a_70><s_b_6281><s_c_7922><|sid_end|><|sid_begin|><s_a_6639><s_b_7928><s_c_715><|sid_end|><|sid_begin|><s_a_7166><s_b_2271><s_c_4774><|sid_end|><|sid_begin|><s_a_7719><s_b_2271><s_c_7679><|sid_end|><|sid_begin|><s_a_1270><s_b_6628><s_c_6777><|sid_end|><|sid_begin|><s_a_5700><s_b_4944><s_c_4900><|sid_end|><|sid_begin|><s_a_1731><s_b_5505><s_c_1365><|sid_end|><|sid_begin|><s_a_942><s_b_4492><s_c_2202><|sid_end|><|sid_begin|><s_a_6892><s_b_1101><s_c_7064><|sid_end|><|sid_begin|><s_a_6696><s_b_8084><s_c_7361><|sid_end|><|sid_begin|><s_a_5599><s_b_7502><s_c_566><|sid_end|><|sid_begin|><s_a_8085><s_b_6988><s_c_6037><|sid_end|><|sid_begin|><s_a_379><s_b_443><s_c_3199><|sid_end|><|sid_begin|><s_a_8119><s_b_8179><s_c_3101><|sid_end|><|sid_begin|><s_a_7724><s_b_3190><s_c_7308><|sid_end|><|sid_begin|><s_a_6627><s_b_7011><s_c_7072><|sid_end|><|sid_begin|><s_a_3501><s_b_3314><s_c_2723><|sid_end|>\\n用户浏览过的商品：<|sid_begin|><s_a_3170><s_b_1292><s_c_3428><|sid_end|><|sid_begin|><s_a_6726><s_b_1041><s_c_5522><|sid_end|><|sid_begin|><s_a_8112><s_b_7974><s_c_6562><|sid_end|><|sid_begin|><s_a_352><s_b_5368><s_c_611><|sid_end|><|sid_begin|><s_a_352><s_b_5368><s_c_611><|sid_end|><|sid_begin|><s_a_1181><s_b_6072><s_c_1181><|sid_end|><|sid_begin|><s_a_2080><s_b_2879><s_c_1673><|sid_end|><|sid_begin|><s_a_2080><s_b_2879><s_c_1673><|sid_end|><|sid_begin|><s_a_7001><s_b_7259><s_c_6653><|sid_end|><|sid_begin|><s_a_3779><s_b_8089><s_c_2230><|sid_end|><|sid_begin|><s_a_3779><s_b_8089><s_c_2230><|sid_end|><|sid_begin|><s_a_3634><s_b_4631><s_c_5974><|sid_end|><|sid_begin|><s_a_1397><s_b_2326><s_c_745><|sid_end|><|sid_begin|><s_a_4781><s_b_7244><s_c_792><|sid_end|><|sid_begin|><s_a_7312><s_b_5871><s_c_7150><|sid_end|><|sid_begin|><s_a_5073><s_b_4285><s_c_601><|sid_end|><|sid_begin|><s_a_362><s_b_6998><s_c_6562><|sid_end|><|sid_begin|><s_a_362><s_b_4319><s_c_6562><|sid_end|><|sid_begin|><s_a_4781><s_b_7244><s_c_792><|sid_end|><|sid_begin|><s_a_6049><s_b_4430><s_c_3428><|sid_end|><|sid_begin|><s_a_5657><s_b_4356><s_c_5792><|sid_end|><|sid_begin|><s_a_5073><s_b_4285><s_c_601><|sid_end|><|sid_begin|><s_a_5657><s_b_4356><s_c_5792><|sid_end|><|sid_begin|><s_a_7465><s_b_6684><s_c_1924><|sid_end|><|sid_begin|><s_a_2279><s_b_7594><s_c_605><|sid_end|><|sid_begin|><s_a_3479><s_b_7230><s_c_6119><|sid_end|><|sid_begin|><s_a_7925><s_b_200><s_c_3964><|sid_end|><|sid_begin|><s_a_362><s_b_4449><s_c_7790><|sid_end|><|sid_begin|><s_a_362><s_b_4449><s_c_7790><|sid_end|><|sid_begin|><s_a_7620><s_b_5589><s_c_1972><|sid_end|><|sid_begin|><s_a_3524><s_b_7045><s_c_3964><|sid_end|><|sid_begin|><s_a_7026><s_b_4411><s_c_5092><|sid_end|><|sid_begin|><s_a_5034><s_b_8046><s_c_3791><|sid_end|><|sid_begin|><s_a_5034><s_b_8046><s_c_3791><|sid_end|><|sid_begin|><s_a_5034><s_b_8046><s_c_3791><|sid_end|><|sid_begin|><s_a_5034><s_b_8046><s_c_3791><|sid_end|><|sid_begin|><s_a_5034><s_b_8046><s_c_3791><|sid_end|><|sid_begin|><s_a_7026><s_b_641><s_c_2494><|sid_end|><|sid_begin|><s_a_7026><s_b_641><s_c_2494><|sid_end|><|sid_begin|><s_a_409><s_b_2573><s_c_3876><|sid_end|><|sid_begin|><s_a_4020><s_b_5153><s_c_501><|sid_end|><|sid_begin|><s_a_4020><s_b_5153><s_c_6326><|sid_end|><|sid_begin|><s_a_362><s_b_6998><s_c_8138><|sid_end|><|sid_begin|><s_a_7057><s_b_3083><s_c_3189><|sid_end|><|sid_begin|><s_a_7947><s_b_4778><s_c_108><|sid_end|><|sid_begin|><s_a_3497><s_b_6111><s_c_1233><|sid_end|><|sid_begin|><s_a_6280><s_b_5203><s_c_337><|sid_end|><|sid_begin|><s_a_7397><s_b_7190><s_c_5310><|sid_end|><|sid_begin|><s_a_7947><s_b_278><s_c_6314><|sid_end|><|sid_begin|><s_a_1040><s_b_4699><s_c_3487><|sid_end|><|sid_begin|><s_a_7947><s_b_4778><s_c_1777><|sid_end|><|sid_begin|><s_a_3598><s_b_6255><s_c_2767><|sid_end|><|sid_begin|><s_a_2666><s_b_4641><s_c_7406><|sid_end|><|sid_begin|><s_a_7401><s_b_3612><s_c_423><|sid_end|><|sid_begin|><s_a_7401><s_b_5654><s_c_6053><|sid_end|><|sid_begin|><s_a_2607><s_b_2827><s_c_2607><|sid_end|><|sid_begin|><s_a_2233><s_b_3612><s_c_423><|sid_end|><|sid_begin|><s_a_2233><s_b_3612><s_c_423><|sid_end|><|sid_begin|><s_a_2675><s_b_5095><s_c_4565><|sid_end|><|sid_begin|><s_a_2233><s_b_4277><s_c_558><|sid_end|><|sid_begin|><s_a_4778><s_b_831><s_c_7360><|sid_end|><|sid_begin|><s_a_7401><s_b_5497><s_c_2607><|sid_end|><|sid_begin|><s_a_775><s_b_4013><s_c_6467><|sid_end|><|sid_begin|><s_a_7259><s_b_6639><s_c_4751><|sid_end|><|sid_begin|><s_a_4336><s_b_1488><s_c_5386><|sid_end|><|sid_begin|><s_a_6413><s_b_6133><s_c_5165><|sid_end|><|sid_begin|><s_a_4190><s_b_4190><s_c_6839><|sid_end|><|sid_begin|><s_a_3899><s_b_3899><s_c_2147><|sid_end|><|sid_begin|><s_a_5417><s_b_5812><s_c_5417><|sid_end|><|sid_begin|><s_a_4171><s_b_288><s_c_7586><|sid_end|><|sid_begin|><s_a_3524><s_b_1544><s_c_7133><|sid_end|><|sid_begin|><s_a_7636><s_b_3832><s_c_7947><|sid_end|><|sid_begin|><s_a_6122><s_b_2761><s_c_5842><|sid_end|><|sid_begin|><s_a_6122><s_b_2761><s_c_5842><|sid_end|><|sid_begin|><s_a_6092><s_b_752><s_c_7406><|sid_end|><|sid_begin|><s_a_4278><s_b_6872><s_c_350><|sid_end|><|sid_begin|><s_a_362><s_b_6998><s_c_6562><|sid_end|><|sid_begin|><s_a_1040><s_b_3970><s_c_3816><|sid_end|><|sid_begin|><s_a_1040><s_b_3970><s_c_5606><|sid_end|><|sid_begin|><s_a_1040><s_b_3970><s_c_3816><|sid_end|><|sid_begin|><s_a_1040><s_b_3970><s_c_3816><|sid_end|><|sid_begin|><s_a_1908><s_b_3970><s_c_1264><|sid_end|><|sid_begin|><s_a_3497><s_b_4778><s_c_2290><|sid_end|><|sid_begin|><s_a_7872><s_b_1875><s_c_7713><|sid_end|><|sid_begin|><s_a_775><s_b_5858><s_c_3611><|sid_end|><|sid_begin|><s_a_8112><s_b_774><s_c_5343><|sid_end|>\\n分析用户的行为偏好，预测用户下一步会点击哪些商品。"
fi
PROMPTS_FILE=${PROMPTS_FILE:-""}
USE_PROMPTS_FILE=${USE_PROMPTS_FILE:-"false"}

if [ ! -f "$PYTHON_SCRIPT" ]; then
    echo "Error: Python script not found: $PYTHON_SCRIPT"
    exit 1
fi

if [ ! -d "$BASE_MODEL" ]; then
    echo "Warning: Model path does not exist: $BASE_MODEL"
fi

echo "========================================"
echo "TreeAttention Latency Profiling"
echo "========================================"
echo "Python script:         $PYTHON_SCRIPT"
echo "Model path:            $BASE_MODEL"
echo "DType:                 $DTYPE"
echo "Beam width:            $BEAM_WIDTH"
echo "Max tokens:            $MAX_TOKENS"
echo "SID-restricted decode: $SID_RESTRICTED_DECODE"
echo "Print top 5 beams:     $PRINT_TOP_5"
echo "Bucket lengths:        $BUCKET_LENGTHS"
echo "Profiler output dir:   $PROFILE_OUTPUT_DIR"
echo "========================================"

CMD=(
    "$PYTHON_CMD" "$PYTHON_SCRIPT"
    --model "$BASE_MODEL"
    --dtype "$DTYPE"
    --beam-width "$BEAM_WIDTH"
    --max-tokens "$MAX_TOKENS"
    --bucket-lengths "$BUCKET_LENGTHS"
    --profile-output-dir "$PROFILE_OUTPUT_DIR"
)

case "$SID_RESTRICTED_DECODE" in
    true) CMD+=(--sid-restricted-decode) ;;
    false) CMD+=(--no-sid-restricted-decode) ;;
    *) echo "Error: SID_RESTRICTED_DECODE must be true or false."; exit 1 ;;
esac

case "$PRINT_TOP_5" in
    true) CMD+=(--print-top-5) ;;
    false) CMD+=(--no-print-top-5) ;;
    *) echo "Error: PRINT_TOP_5 must be true or false."; exit 1 ;;
esac

if [ "$USE_PROMPTS_FILE" = "true" ]; then
    if [ -z "$PROMPTS_FILE" ]; then
        echo "Error: USE_PROMPTS_FILE=true but PROMPTS_FILE is empty."
        exit 1
    fi
    CMD+=(--prompts-file "$PROMPTS_FILE")
else
    CMD+=(--prompt "$PROMPT")
fi

echo ""
echo "Running command:"
printf ' %q' "${CMD[@]}"
echo ""
echo ""

"${CMD[@]}"

echo ""
echo "========================================"
echo "TreeAttention latency profiling completed"
echo "Profile trace: $PROFILE_OUTPUT_DIR"
echo "========================================"
