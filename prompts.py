"""Prompt templates for independent LLM annotation agents.

The wording follows the complete instructions presented in Figure 3 of the
manuscript. Each function returns the prompt for one construct and one post.
"""


HELP_LABELS = ("Instrumental", "Psychological", "Non-help")


def help_type_prompt(text: str, language: str) -> str:
    if language == "zh":
        return (
            "角色：求助类型分类员。\n"
            f"背景：灾害事件中的单条微博。\n{text}\n\n"
            "任务：将帖子分类为以下三类之一：\n"
            "- Instrumental：对具体有形援助的操作性请求。\n"
            "- Psychological：明确或清楚地寻求情绪或心理支持。\n"
            "- Non-help：一般信息或评论、未寻求支持的痛苦表达，或向他人表达支持/团结。\n\n"
            "指令：仅依据沟通意图进行判断。\n"
            "输出：一个标签（Instrumental、Psychological 或 Non-help）。"
        )
    return (
        "Role: Help-type classification agent.\n"
        f"Context: Single post from a disaster event.\n{text}\n\n"
        "Task: Classify into one of:\n"
        "- Instrumental: operational request for tangible assistance.\n"
        "- Psychological: explicitly or clearly seeks emotional or psychological support.\n"
        "- Non-help: general information or commentary, distress expression without support-seeking, or support/solidarity directed to others.\n\n"
        "Instruction: Base the decision on communicative intent only.\n"
        "Output: one label (Instrumental, Psychological, or Non-help)."
    )


def distress_prompt(text: str, language: str) -> str:
    if language == "zh":
        return (
            "角色：情绪评估员。\n"
            f"背景：单条帖子。\n{text}\n\n"
            "任务：评估痛苦强度（0–1）：\n"
            "- 0：中性/正向\n"
            "- ≥0.5：明显负面\n"
            "- 1：极度痛苦\n\n"
            "指令：只关注情绪语气。忽略求助类型和信息内容。\n"
            "输出：0 到 1 之间的数值。"
        )
    return (
        "Role: Emotion assessment agent.\n"
        f"Context: Single post.\n{text}\n\n"
        "Task: Rate distress intensity (0–1):\n"
        "- 0: neutral/positive\n"
        "- >=0.5: clearly negative\n"
        "- 1: extreme distress\n\n"
        "Instruction: Focus on emotional tone only. Ignore help type and information content.\n"
        "Output: numeric score in [0,1]."
    )


def info_prompt(text: str, language: str) -> str:
    if language == "zh":
        return (
            "角色：操作性信息评估员。\n"
            f"背景：单条帖子。\n{text}\n\n"
            "任务：根据帖子对支持或求助提供清晰、具体信息的程度，评估信息具体性（0–1）。\n\n"
            "指令：只评估操作性细节。忽略情绪语气和求助类型。\n"
            "输出：0 到 1 之间的数值。"
        )
    return (
        "Role: Operational information assessment agent.\n"
        f"Context: Single post.\n{text}\n\n"
        "Task: Rate information specificity (0–1) based on the extent to which the post provides clear and concrete information about support or help-seeking.\n\n"
        "Instruction: Assess operational detail only. Ignore emotional tone and help type.\n"
        "Output: numeric score in [0,1]."
    )
