"""Prompt templates for independent LLM annotation agents."""


HELP_LABELS = ("Instrumental", "Psychological", "Non-help")


def help_type_prompt(text: str, language: str) -> str:
    if language == "zh":
        return (
            "角色：灾难社交媒体求助类型分类员。\n"
            "背景：下面是一条灾难事件中的微博文本。\n\n"
            "任务：只根据发帖人的主要沟通意图，将文本分类为以下三类之一：\n"
            "- Instrumental：请求具体、可操作的有形帮助，例如救援、物资、避难、转移。\n"
            "- Psychological：表达恐惧、悲伤、焦虑、无助或寻求心理/情感支持，但没有具体可操作救援请求。\n"
            "- Non-help：新闻、公告、转发信息、评论、祈福、一般信息或与求助无关的内容。\n\n"
            "重要要求：只判断沟通意图。不要因为文本包含地点、联系方式或状态细节就自动判为 Instrumental。\n"
            "输出要求：只输出一个标签：Instrumental、Psychological 或 Non-help。\n\n"
            f"文本：{text}"
        )
    return (
        "Role: Help-type classification agent.\n"
        "Context: The following text is a single social media post from a disaster event.\n\n"
        "Task: Classify the post by the author's primary communicative intent into one of three labels:\n"
        "- Instrumental: an operational request for tangible help such as rescue, supplies, shelter, or evacuation.\n"
        "- Psychological: expression of fear, grief, anxiety, helplessness, or need for emotional support without a specific actionable rescue request.\n"
        "- Non-help: news, announcements, general information, commentary, solidarity, or content unrelated to help-seeking.\n\n"
        "Important: Base the decision on communicative intent only. Do not classify a post as Instrumental merely because it contains location, contact, or status details.\n"
        "Output exactly one label: Instrumental, Psychological, or Non-help.\n\n"
        f"Text: {text}"
    )


def distress_prompt(text: str, language: str) -> str:
    if language == "zh":
        return (
            "角色：灾难社交媒体情绪强度评估员。\n"
            "背景：下面是一条灾难事件中的微博文本。\n\n"
            "任务：只评估文本的负面情绪/痛苦强度，输出 0 到 1 之间的数值。\n"
            "- 0：中性或正向情绪。\n"
            "- 0.5：明确负面情绪，例如担心、害怕、焦虑、悲伤、紧急。\n"
            "- 1：极端痛苦、恐惧、绝望或高度危急的情绪表达。\n\n"
            "重要要求：只关注情绪语气。忽略求助类型、信息完整性和是否可操作。\n"
            "输出要求：只输出一个 0 到 1 之间的数字。\n\n"
            f"文本：{text}"
        )
    return (
        "Role: Distress-intensity scoring agent.\n"
        "Context: The following text is a single social media post from a disaster event.\n\n"
        "Task: Rate only the intensity of negative affect or distress on a 0 to 1 scale.\n"
        "- 0: neutral or positive.\n"
        "- 0.5: clearly negative, such as worry, fear, anxiety, grief, or urgency.\n"
        "- 1: extreme distress, fear, despair, or highly urgent emotional expression.\n\n"
        "Important: Focus only on emotional tone. Ignore help type, information completeness, and actionability.\n"
        "Output exactly one number between 0 and 1.\n\n"
        f"Text: {text}"
    )


def info_prompt(text: str, language: str) -> str:
    if language == "zh":
        return (
            "角色：灾难社交媒体信息完整性评估员。\n"
            "背景：下面是一条灾难事件中的微博文本。\n\n"
            "任务：只根据可用于定位、联系和判断救援状态的信息完整程度，输出 0 到 1 之间的数值。\n"
            "评分依据包括：\n"
            "- 地点信息，例如城市、区县、街道、小区、建筑、道路或坐标。\n"
            "- 联系信息，例如电话、账号、联系人或可联系渠道。\n"
            "- 状态/需求信息，例如人数、被困状态、水位、所需物资、救援进展。\n\n"
            "重要要求：只关注信息内容。忽略情绪语气和求助类型。\n"
            "输出要求：只输出一个 0 到 1 之间的数字。\n\n"
            f"文本：{text}"
        )
    return (
        "Role: Information-completeness scoring agent.\n"
        "Context: The following text is a single social media post from a disaster event.\n\n"
        "Task: Rate only how complete the actionable disaster information is on a 0 to 1 scale.\n"
        "Consider the presence of:\n"
        "- Location information, such as city, neighborhood, street, building, road, or coordinates.\n"
        "- Contact information, such as phone number, handle, person, or reachable channel.\n"
        "- Status or need details, such as number of people, trapped condition, water level, requested supplies, or rescue progress.\n\n"
        "Important: Focus only on informational content. Ignore emotional tone and help type.\n"
        "Output exactly one number between 0 and 1.\n\n"
        f"Text: {text}"
    )
