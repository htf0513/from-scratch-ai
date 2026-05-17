"""
手写 AI 工具调用系统
From-scratch implementation
"""

# === Block 1 (python) ===
import inspect
import json
from typing import Dict, Any, Callable, get_type_hints

class ToolRegistry:
    """工具注册中心——维护所有可用工具的元信息和实现"""
    
    def __init__(self):
        self._tools: Dict[str, Dict[str, Any]] = {}
    
    def register(self, func: Callable):
        """通过装饰器注册工具函数"""
        sig = inspect.signature(func)
        hints = get_type_hints(func)
        
        # 提取函数名和描述
        name = func.__name__
        doc = inspect.getdoc(func) or ""
        # 取第一行作为简短描述
        description = doc.split("\n")[0] if doc else ""
        
        # 构建 parameters JSON Schema
        properties = {}
        required = []
        
        for param_name, param in sig.parameters.items():
            # 跳过 self
            if param_name == "self":
                continue
            
            # 默认类型为 string
            param_type = hints.get(param_name, str)
            json_type = self._type_to_json_type(param_type)
            
            prop = {"type": json_type}
            
            # 如果在类型注解中有更详细的描述（通过 Annotated），也提取
            if hasattr(param_type, "__metadata__"):
                prop["description"] = param_type.__metadata__[0]
            
            properties[param_name] = prop
            
            # 没有默认值的参数是必需的
            if param.default is inspect.Parameter.empty:
                required.append(param_name)
        
        schema = {
            "type": "object",
            "properties": properties,
            "required": required
        }
        
        self._tools[name] = {
            "name": name,
            "description": description,
            "parameters": schema,
            "function": func
        }
        
        return func
    
    def _type_to_json_type(self, py_type) -> str:
        mapping = {
            str: "string",
            int: "integer",
            float: "number",
            bool: "boolean",
            list: "array",
            dict: "object"
        }
        return mapping.get(py_type, "string")
    
    def get_openai_tools(self) -> list:
        """返回 OpenAI 兼容的 tools 列表"""
        tools = []
        for t in self._tools.values():
            tools.append({
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t["parameters"]
                }
            })
        return tools
    
    def execute(self, name: str, arguments: Dict) -> Any:
        """执行已注册的工具函数"""
        if name not in self._tools:
            raise ValueError(f"工具 '{name}' 未注册")
        return self._tools[name]["function"](**arguments)


# ========== 使用示例 ==========

registry = ToolRegistry()

@registry.register
def get_weather(city: str) -> str:
    """获取指定城市的当前天气"""
    # 模拟天气 API
    weather_data = {
        "北京": "晴，25°C，湿度30%",
        "上海": "多云，22°C，湿度65%",
        "深圳": "阵雨，28°C，湿度80%",
        "杭州": "阴天，20°C，湿度70%",
    }
    return weather_data.get(city, f"未找到 {city} 的天气数据")

@registry.register
def calculate(expression: str) -> float:
    """执行数学计算"""
    # 安全计算（仅允许数字和运算符）
    allowed = set("0123456789+-*/.() ")
    if not all(c in allowed for c in expression):
        raise ValueError("表达式包含非法字符")
    return eval(expression)

@registry.register
def get_current_time() -> str:
    """获取当前时间"""
    from datetime import datetime
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


# === Block 2 (python) ===
import requests

class ModelClient:
    """通用的 LLM 客户端，兼容 OpenAI 接口"""
    
    def __init__(self, api_key: str, base_url: str = "https://api.openai.com/v1"):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
    
    def chat_completion(self, messages: list, tools: list = None) -> dict:
        """调用模型，支持 tools 参数"""
        url = f"{self.base_url}/chat/completions"
        
        payload = {
            "model": "gpt-4o",  # 可通过参数配置
            "messages": messages,
            "temperature": 0.1,   # 工具调用用低温度更稳定
        }
        
        if tools:
            payload["tools"] = tools
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        resp = requests.post(url, json=payload, headers=headers)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]


# === Block 3 (python) ===
class ToolAgent:
    """智能工具调度器——串联 LLM 决策与工具执行"""
    
    def __init__(self, registry: ToolRegistry, model_client: ModelClient):
        self.registry = registry
        self.model = model_client
        self.system_prompt = self._build_system_prompt()
    
    def _build_system_prompt(self) -> str:
        return """你是智能助手，可以使用工具来完成用户的请求。
执行流程：
1. 如果需要使用工具，返回 tool_calls
2. 等工具执行结果返回后，再用自然语言回复用户
注意：如果工具返回了结果，请基于结果组织回答，不要重新调用相同工具。"""
    
    def run(self, user_message: str, max_tool_rounds: int = 5) -> str:
        """
        运行 Agent，自动处理多轮工具调用。
        
        Args:
            user_message: 用户输入
            max_tool_rounds: 最大工具调用轮数（防止死循环）
        
        Returns:
            最终的文本回复
        """
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_message}
        ]
        
        tools_config = self.registry.get_openai_tools()
        current_round = 0
        
        while current_round < max_tool_rounds:
            current_round += 1
            
            # Step 1: 调用模型
            message = self.model.chat_completion(messages, tools_config)
            
            # Step 2: 检查模型是否调用了工具
            if not message.get("tool_calls"):
                # 模型选择直接回复 → 返回最终结果
                return message["content"]
            
            # Step 3: 模型决定调用工具 → 把模型回复加入历史
            messages.append(message)
            
            # Step 4: 逐一执行工具
            for tool_call in message["tool_calls"]:
                func_name = tool_call["function"]["name"]
                try:
                    arguments = json.loads(tool_call["function"]["arguments"])
                except json.JSONDecodeError:
                    arguments = {}
                
                print(f"  → 调用工具: {func_name}({arguments})")
                
                try:
                    result = self.registry.execute(func_name, arguments)
                    result_str = str(result)
                except Exception as e:
                    result_str = f"错误: {str(e)}"
                
                # Step 5: 把工具执行结果注入消息历史
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call["id"],
                    "content": result_str
                })
            
            # 继续循环—模型将基于工具结果做二次推理
        
        # 超过最大轮数，强制从最后一条历史中提取回复
        return "工具调用次数过多，请简化请求。"


# === Block 4 (python) ===
# 初始化
registry = ToolRegistry()

@registry.register
def get_weather(city: str) -> str:
    """获取指定城市的当前天气"""
    weather_data = {
        "北京": "晴，25°C，湿度30%",
        "上海": "多云，22°C，湿度65%",
        "深圳": "阵雨，28°C，湿度80%",
    }
    return weather_data.get(city, f"未找到 {city} 的天气数据")

@registry.register
def calculate(expression: str) -> float:
    """执行数学计算"""
    allowed = set("0123456789+-*/.() ")
    if not all(c in allowed for c in expression):
        raise ValueError("表达式包含非法字符")
    return eval(expression)

# 这里使用 OpenAI 兼容接口，可换成任何兼容服务
model = ModelClient(api_key="your-api-key", base_url="https://api.openai.com/v1")
agent = ToolAgent(registry=registry, model_client=model)

# 测试多工具协作
response = agent.run("北京今天多少度？再帮我算一下 25 的平方根是多少。")
print(response)


# === Block 5 (python) ===
# 切换到 DeepSeek
model = ModelClient(
    api_key="sk-deepseek-xxx", 
    base_url="https://api.deepseek.com/v1"
)

# 切换到 Qwen（通过阿里云百炼）
model = ModelClient(
    api_key="sk-alibaba-xxx",
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
)

# 切换到 GLM
model = ModelClient(
    api_key="sk-glm-xxx",
    base_url="https://open.bigmodel.cn/api/paas/v4"
)


# === Block 6 (python) ===
# 用 vLLM 本地部署 Qwen2.5
# $ vllm serve Qwen/Qwen2.5-14B-Instruct \
#     --enable-auto-tool-choice \
#     --tool-call-parser hermes

# 客户端只需要改 base_url
local_model = ModelClient(
    api_key="not-needed",  # 本地部署不需要 API Key
    base_url="http://localhost:8000/v1"
)


# === Block 7 (python) ===
# 错误示例：先后调用依赖关系
# Step 1: 模型调用 create_file(name="data.txt")
# Step 2: 模型调用 write_file(name="data.txt") 
# 虽然看起来串行，但并行执行时 Step 2 可能先于 Step 1 完成！

# 解决方案：在工具描述中声明依赖
@registry.register
def read_file_and_process(filename: str) -> str:
    """读取文件内容并处理（文件必须先存在）"""
    # 把两个依赖操作合并到一个工具中
    ...


# === Block 8 (python) ===
class RobustToolAgent(ToolAgent):
    """带错误重试的 Agent"""
    
    def run(self, user_message: str, max_retries: int = 2) -> str:
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_message}
        ]
        
        tools_config = self.registry.get_openai_tools()
        retries = 0
        
        while retries <= max_retries:
            message = self.model.chat_completion(messages, tools_config)
            
            if message.get("tool_calls"):
                messages.append(message)
                
                for tool_call in message["tool_calls"]:
                    func_name = tool_call["function"]["name"]
                    try:
                        arguments = json.loads(tool_call["function"]["arguments"])
                    except json.JSONDecodeError as e:
                        # 参数解析失败 → 告诉模型参数格式不对
                        messages.append({
                            "role": "tool",
                            "tool_call_id": tool_call["id"],
                            "content": f"参数解析失败: {e}"
                        })
                        continue
                    
                    try:
                        result = self.registry.execute(func_name, arguments)
                        messages.append({
                            "role": "tool",
                            "tool_call_id": tool_call["id"],
                            "content": str(result)
                        })
                    except Exception as e:
                        messages.append({
                            "role": "tool",
                            "tool_call_id": tool_call["id"],
                            "content": f"执行错误: {str(e)}"
                        })
                continue  # 继续下一轮决策
            
            return message["content"]
        
        return "达到最大重试次数，请稍后再试。"


# === Block 9 (python) ===
def stream_with_tool_check(messages, tools):
    """流式输出 + 工具调用混合模式"""
    # 先非流式调用一次，检查是否触发工具
    first_pass = model.chat_completion(messages, tools)
    
    if first_pass.get("tool_calls"):
        # 触发工具 → 走工具调用流程
        return handle_tool_calls(first_pass, messages, tools)
    
    # 没有工具调用 → 流式输出给用户
    return stream_full_response(messages)


# === Block 10 (python) ===
@registry.register
def query_database(sql: str) -> list:
    """查询数据库"""


# === Block 11 (python) ===
@registry.register
def query_database(sql: str) -> list:
    """执行 SQL 查询并返回结果。仅支持 SELECT 语句。
    
    示例: query_database("SELECT name, age FROM users WHERE age > 18")
    注意: 不支持 INSERT/UPDATE/DELETE
    """


# === Block 12 (python) ===
@registry.register
def search_products(
    keyword: str,
    max_price: float = None,
    category: str = None,
    page: int = 1,
    page_size: int = 20
) -> list:
    """搜索商品目录
    
    参数:
        keyword: 搜索关键词
        max_price: 最高价格（单位：元）
        category: 商品分类
        page: 页码（从1开始）
        page_size: 每页数量（1-100）
    """


# === Block 13 (python) ===
# 输入验证
def execute_safely(name: str, arguments: Dict) -> str:
    """带安全检查的工具执行"""
    SAFE_TOOLS = {"get_weather", "calculate", "get_time"}
    
    if name not in SAFE_TOOLS:
        return f"错误：禁止调用未注册工具 '{name}'"
    
    # 参数长度限制
    args_str = json.dumps(arguments)
    if len(args_str) > 4096:
        return "错误：参数过长"
    
    # 递归深度限制（防止嵌套 JSON 递归攻击）
    def check_depth(obj, depth=0):
        if depth > 5:
            raise ValueError("嵌套过深")
        if isinstance(obj, dict):
            for v in obj.values():
                check_depth(v, depth + 1)
        elif isinstance(obj, list):
            for item in obj:
                check_depth(item, depth + 1)
    
    try:
        check_depth(arguments)
        result = registry.execute(name, arguments)
        return str(result)[:10000]  # 结果长度限制
    except Exception as e:
        return f"执行错误: {str(e)}"


# === Block 14 (python) ===
class SafeToolAgent(ToolAgent):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._call_history = []  # 记录工具调用历史
    
    def _is_repeating(self, func_name: str, arguments: Dict) -> bool:
        """检测重复调用"""
        call_key = (func_name, json.dumps(arguments, sort_keys=True))
        if self._call_history.count(call_key) >= 3:
            return True
        self._call_history.append(call_key)
        return False
    
    def run(self, user_message: str):
        self._call_history = []
        # ... 其余逻辑不变，但在执行前调用 _is_repeating


# === Block 15 (python) ===
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("tool_agent")

# 每个关键步骤记录日志
logger.info(f"模型请求: {len(messages)} 条消息, {len(tools)} 个工具")
logger.info(f"工具调用: {func_name}({arguments})")
logger.info(f"工具结果: {result_str[:200]}...")  # 截断长结果
logger.info(f"最终回复: {final_response[:200]}...")


# === Block 16 (python) ===
def safe_json_parse(text: str) -> Dict:
    """安全的 JSON 解析，带自动修复"""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # 尝试修复常见问题
        import re
        # 把单引号替换为双引号
        text = text.replace("'", '"')
        # 修复未引号的键名（Python dict 语法）
        text = re.sub(r'([{,])\s*(\w+)\s*:', r'\1"\2":', text)
        try:
            return json.loads(text)
        except:
            raise ValueError(f"无法解析参数 JSON: {text}")

