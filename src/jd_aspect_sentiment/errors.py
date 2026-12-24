"""项目自定义异常。"""


class DataValidationError(ValueError):
    """输入数据缺失、格式错误或清洗后无有效记录。"""


class ConfigError(ValueError):
    """运行参数不合法。"""
