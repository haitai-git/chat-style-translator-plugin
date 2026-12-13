"""按已发送的群聊用语和当前回复的语境调整微调请求。"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter, OrderedDict, deque

from .reply_context import ReplyContext


_CATCHPHRASES = (
    "笑死", "不是哥们", "你这", "好家伙", "我寻思", "说真的", "说实话",
    "讲道理", "说白了", "有一说一", "绷不住", "难绷", "太抽象了", "这也太", "我真服了",
    "我服了", "属实", "你别说", "好好好", "行行行", "真的假的", "还真是", "怎么说呢",
)
_SERIOUS = re.compile(
    r"认真(?:点|问|说|的|聊|讨论)|说正事|不开玩笑|(?:别|不要)(?:闹|笑|开玩笑|玩梗|调侃)|求助|救急|急需|急用|"
    r"请教|请问|麻烦(?:帮|看|确认)|帮我(?:查|看|确认|解决)|怎么办|怎么(?:解决|处理|修复|安装|设置)|"
    r"报错|故障|崩溃|出事|受伤|住院|生病|去世|难受|难过|焦虑|抑郁|失业|失恋|分手|报警|被骗|对不起"
)
_BANTER = re.compile(
    r"哈{2,}|笑死|笑不活|绷不住|难绷|开个玩笑|互怼|互损|菜就多练|又菜又爱玩|你真菜|你个菜|"
    r"你也配|就这[？?！!]|你行你上|菜狗|菜鸡|嘴硬|吊毛|沙雕|太抽象|乐死|蚌埠住|狗头|斗图"
)
_PAST_CUE = re.compile(
    r"上一?(?:次|回|局|把|周|学期)|上个?(?:月|星期|礼拜|赛季|学期)|那一?(?:次|回|天|年|晚|会儿)|"
    r"前[几两二三四五六七八九十]+个?(?:天|周|月|年|次|星期|礼拜)|"
    r"之前|以前|从前|刚才|刚刚|方才|先前|当年|当时|当初|曾[在经说提]|去年|昨天|前天|昨晚|前晚|"
    r"那时候|前阵子|前段时间|老规矩|老样子|老毛病|每[次回]都|又是你|(?:我|你|咱|还)记得|"
    r"你不是说|早就|说好(?:的|了)|"
    r"(?:去|来)过(?!来|去|生日|年|节|日子|马路|夜)|"
    r"(?:说|讲|提|答应|承诺|聊|玩|见|看|听|遇到|干|做|打|发|输|赢|吃|试|用|买|告诉|约)过(?!来|去)"
)
_MENTION = re.compile(r"[@＠][\w.-]+")
_PERSON = re.compile(r"[我你她它]们?|(?<!其)他们?|对方|群主|管理员")


def _compact(text: str) -> str:
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", text).casefold())


class CatchphraseHistory:
    """每条已发送的文字只存命中的词，同一条里重复出现也只计一次。"""

    def __init__(self, extra: str = "") -> None:
        terms = (_compact(item) for item in re.split(r"[,，、;\n；]", extra))
        custom = list(dict.fromkeys(word for word in terms if 2 <= len(word) <= 16))
        self.terms = tuple(dict.fromkeys((*_CATCHPHRASES, *custom[:40])))
        self._recent: OrderedDict[tuple[str, str], deque[tuple[int | None, tuple[str, ...]]]] = OrderedDict()

    def record(self, key: tuple[str, str], text: str, message_id: str = "") -> None:
        compact = _compact(text)
        if not compact:
            return
        if key not in self._recent:
            if len(self._recent) >= 512:
                self._recent.popitem(last=False)
            self._recent[key] = deque(maxlen=20)
        # 只在本群的短窗口内按消息编号去重，不存原文。不同编号的复读仍逐条计数。
        recent = self._recent[key]
        receipt = hash(message_id) if message_id else None
        if receipt is not None and any(stored == receipt for stored, _ in recent):
            return
        self._recent.move_to_end(key)
        recent.append((receipt, tuple(word for word in self.terms if word in compact)))

    def frequent(self, key: tuple[str, str], threshold: int) -> tuple[str, ...]:
        counts = Counter(word for _, reply in self._recent.get(key, ()) for word in reply)
        return tuple(word for word, count in counts.most_common() if count >= threshold)


def adds_frequent_phrase(original: str, rewritten: str, frequent: tuple[str, ...]) -> bool:
    before, after = _compact(original), _compact(rewritten)
    return any(after.count(word) > before.count(word) for word in frequent)


def adjust_strength(base: int, context: ReplyContext, draft: str) -> tuple[int, str]:
    """求助和严肃话题优先。只有明确的玩笑信号才能调高强度。"""

    if base <= 0:
        return 0, ""
    conversation = context.search_text()
    if _SERIOUS.search(draft) or _SERIOUS.search(conversation):
        return max(1, base - 30), "认真或求助"
    if _BANTER.search(conversation) or _BANTER.search(draft):
        return min(100, base + 15), "玩笑或互怼"
    return base, "日常聊天"


def _past_claims(text: str) -> list[str]:
    # “上次，某人做了某事”中的时间、人物和事件一起核对，允许调整标点和句尾助词。
    text = re.sub(r"[\s,、]+", "", unicodedata.normalize("NFKC", text))
    return [
        clause.rstrip("啊呀吧哦嘛啦呢呗")
        for clause in re.split(r"[。.!?;]", text)
        if _PAST_CUE.search(clause)
    ]


def preserves_experiences(original: str, rewritten: str) -> bool:
    if _MENTION.findall(original) != _MENTION.findall(rewritten):
        return False
    # “我告诉他”改成“他告诉我”也会改变事实。允许口语中省略主语。
    before = _PERSON.findall(original.replace("咱", "我").replace("您", "你"))
    after = _PERSON.findall(rewritten.replace("咱", "我").replace("您", "你"))
    if before and after and before != after:
        # 口语可省略人称，但保留下来的人称应当仍按原顺序出现。
        shorter, longer = sorted((before, after), key=len)
        remaining = iter(longer)
        if not all(person in remaining for person in shorter):
            return False
    return _past_claims(original) == _past_claims(rewritten)
