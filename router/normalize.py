"""Shared preprocessing for model fitting, offline scoring and serving."""

import re
import unicodedata

_URL = re.compile(r"(?:https?://|www\.)[^\s\u4e00-\u9fff]+", re.I)
_MAIL = re.compile(r"[\w.+-]+@[\w.-]+\.\w+", re.ASCII)
_PLACEHOLDER = re.compile(
    r"\[(?:数字|日期|金额|时间|姓名|地址|站点|电话|组织机构|链接|身份证号|邮箱)x\]", re.I
)
_IDENT = re.compile(r"\[?(?:orderid|userid|shopid|skuid|sku|订单号)[_:\s-]*\d+\]?", re.I)
_CONTACT = re.compile(r"(?:\+?86[- ]?)?1[3-9](?:[ -]?\d){9}|(?:\d[ -]?){6,}\d[Xx]?")
_EMOJI = re.compile(r"#E-[\w-]+|#[A-Za-z0-9_]{1,12}#", re.ASCII)
_GREETING = re.compile(
    r"^(?:(?:你|您)好(?:啊|呀|亲)?|麻烦(?:你|您)?|请问(?:一下)?|我(?:想|要)(?:问|咨询)(?:下|一下)?|亲|客服)+"
)
_HAN = re.compile(r"[\u4e00-\u9fff]")


def clean(text: str) -> str:
    """Mask common identifiers. Never treat this as comprehensive PII detection."""
    s = unicodedata.normalize("NFKC", text)
    for rule in (_URL, _MAIL, _PLACEHOLDER, _IDENT, _CONTACT, _EMOJI):
        s = rule.sub(" ", s)
    s = "".join(ch for ch in s if not unicodedata.category(ch).startswith("C"))
    return re.sub(r"\s+", "", s).lower()


def canonical(text: str) -> str:
    return _GREETING.sub("", "".join(_HAN.findall(clean(text))))
