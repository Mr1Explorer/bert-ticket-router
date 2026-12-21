"""One primary intent per message. Queue names are illustrative, not live integrations."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Intent:
    title: str
    queue: str


INTENTS = {
    "s": Intent("发货与出库", "仓储发货组"),
    "d": Intent("配送进度与安排", "配送调度组"),
    "e": Intent("履约异常", "物流核查组"),
    "a": Intent("修改收货信息", "订单服务组"),
    "c": Intent("取消与拒收", "订单服务组"),
    "r": Intent("退换与取件", "退换服务组"),
    "q": Intent("质量与维修", "技术售后组"),
    "f": Intent("退款与退回款项", "退款核算组"),
    "i": Intent("发票服务", "发票服务组"),
    "p": Intent("价格与优惠", "价格权益组"),
    "g": Intent("商品与库存", "商品咨询组"),
    "m": Intent("付款与扣款", "支付支持组"),
    "x": Intent("其他或信息不足", "人工复核"),
}
CODES = tuple(INTENTS)
REVIEW = "x"
