"""
手写多智能体协作系统
From-scratch implementation
"""

# === Block 1 (python) ===
import json
import logging
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("multi_agent")

@dataclass
class Message:
    """Agent 间传递的消息"""
    sender: str
    recipient: str          # "all" 表示广播
    content: str
    message_type: str = "text"       # text / task / result / error / command
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    
    def to_dict(self) -> dict:
        return {
            "sender": self.sender,
            "recipient": self.recipient,
            "content": self.content,
            "message_type": self.message_type,
            "metadata": self.metadata,
            "timestamp": self.timestamp
        }

class BaseAgent(ABC):
    """所有 Agent 的抽象基类"""
    
    def __init__(self, name: str, system_prompt: str, 
                 model_client: Any, max_turns: int = 3):
        self.name = name
        self.system_prompt = system_prompt
        self.model = model_client
        self.max_turns = max_turns
        self.mailbox: List[Message] = []  # 收件箱
        self.history: List[Message] = []   # 已处理的消息
    
    def receive(self, message: Message):
        """接收消息到收件箱"""
        self.mailbox.append(message)
    
    @abstractmethod
    def process(self) -> List[Message]:
        """处理收件箱中的消息，返回发往外部的消息列表"""
        pass
    
    def _call_llm(self, messages: list) -> str:
        """调用 LLM（简化的工具调用）"""
        payload = {
            "model": "gpt-4o",
            "messages": messages,
            "temperature": 0.3,
        }
        # 实际的模型调用
        response = self.model.chat_completion(payload)
        return response["content"]
    
    def get_conversation_context(self) -> list:
        """构建包含系统提示和历史上下文的对话"""
        ctx = [{"role": "system", "content": self.system_prompt}]
        
        for msg in self.history[-10:]:  # 保留最近 10 条
            role = "user" if msg.sender != self.name else "assistant"
            ctx.append({"role": role, "content": f"[来自 {msg.sender}]: {msg.content}"})
        
        return ctx
    
    def clear_mailbox(self):
        """清空收件箱"""
        self.mailbox.clear()


# === Block 2 (python) ===
class ResearcherAgent(BaseAgent):
    """搜索研究员——负责查找和整理信息"""
    
    def __init__(self, name: str, model_client: Any):
        super().__init__(
            name=name,
            system_prompt=(
                "你是研究分析员。你的职责是：\n"
                "1. 理解收到的研究任务\n"
                "2. 利用可用的工具查找信息\n"
                "3. 整理高质量的研究摘要返回\n"
                "如果无法找到信息，明确说明不确定性，不要编造数据。"
            ),
            model_client=model_client
        )
    
    def process(self) -> List[Message]:
        outputs = []
        
        for msg in self.mailbox:
            self.history.append(msg)
            
            if msg.message_type == "task":
                context = self.get_conversation_context()
                context.append({"role": "user", "content": msg.content})
                
                # 研究分析
                research_result = self._call_llm(context)
                
                outputs.append(Message(
                    sender=self.name,
                    recipient=msg.sender,  # 回复给发送者
                    content=research_result,
                    message_type="result",
                    metadata={"original_task": msg.content}
                ))
        
        self.clear_mailbox()
        return outputs


class AnalystAgent(BaseAgent):
    """分析员——负责深度分析和对比"""
    
    def __init__(self, name: str, model_client: Any):
        super().__init__(
            name=name,
            system_prompt=(
                "你是数据分析师。你的专长是：\n"
                "1. 对比不同来源的数据\n"
                "2. 识别趋势和异常\n"
                "3. 给出数据驱动的洞察\n"
                "输出结构化分析，包含明确的数据支撑。"
            ),
            model_client=model_client
        )
    
    def process(self) -> List[Message]:
        outputs = []
        
        for msg in self.mailbox:
            self.history.append(msg)
            
            if msg.message_type in ("task", "result"):
                context = self.get_conversation_context()
                context.append({"role": "user", "content": msg.content})
                
                analysis = self._call_llm(context)
                
                outputs.append(Message(
                    sender=self.name,
                    recipient=msg.sender,
                    content=analysis,
                    message_type="result"
                ))
        
        self.clear_mailbox()
        return outputs


class WriterAgent(BaseAgent):
    """写手——负责最终输出格式化"""
    
    def __init__(self, name: str, model_client: Any):
        super().__init__(
            name=name,
            system_prompt=(
                "你是专业写手。你的职责：\n"
                "1. 基于研究结果和分析输出，组织成通顺的文章\n"
                "2. 确保逻辑连贯、语言流畅\n"
                "3. 保持客观中立，不要添加原文中没有的数据\n"
                "注意：引用时注明数据来源。"
            ),
            model_client=model_client
        )
    
    def process(self) -> List[Message]:
        outputs = []
        
        for msg in self.mailbox:
            self.history.append(msg)
            
            if msg.message_type == "result":
                context = self.get_conversation_context()
                context.append({"role": "user", "content": 
                    f"请基于以下信息，撰写最终报告：\n\n{msg.content}"})
                
                final_text = self._call_llm(context)
                
                outputs.append(Message(
                    sender=self.name,
                    recipient=msg.sender,
                    content=final_text,
                    message_type="result"
                ))
        
        self.clear_mailbox()
        return outputs


# === Block 3 (python) ===
class Orchestrator:
    """多 Agent 系统的编排器"""
    
    def __init__(self, agents: Dict[str, BaseAgent], 
                 model_client: Any,
                 max_rounds: int = 10):
        self.agents = agents
        self.model = model_client
        self.max_rounds = max_rounds
        
        self.orchestrator_prompt = (
            "你是多 Agent 系统的编排器。你的角色：\n"
            "1. 拆解用户的任务为子任务\n"
            "2. 为每个子任务选择最合适的 Agent\n"
            f"可用 Agent: {', '.join(agents.keys())}\n"
            "3. 根据 Agent 的返回结果决定下一步\n"
            "   - 结果为 'SUMMARY' 类型时，整理最终输出\n"
            "   - 结果仍需处理时，继续分派\n"
            "输出格式：\n"
            "   ASSIGN:<agent_name>:<task_description>\n"
            "   SUMMARY:<final_output>"
        )
    
    def _plan(self, user_request: str, context: list) -> str:
        """编排器推理决策"""
        messages = [
            {"role": "system", "content": self.orchestrator_prompt},
            *context,
            {"role": "user", "content": user_request}
        ]
        return self._call_llm(messages)
    
    def _call_llm(self, messages: list) -> str:
        payload = {
            "model": "gpt-4o",
            "messages": messages,
            "temperature": 0.2,  # 编排决策用低温度
        }
        resp = self.model.chat_completion(payload)
        return resp["content"]
    
    def run(self, user_request: str) -> str:
        """执行 Multi-Agent 流程"""
        
        # 消息总线：存储所有 Agent 产生的消息
        message_queue: List[Message] = []
        context_history = []
        
        # Step 1: 编排器首次规划
        plan = self._plan(user_request, [])
        logger.info(f"[Orchestrator] 规划: {plan}")
        
        round_count = 0
        
        while round_count < self.max_rounds:
            round_count += 1
            logger.info(f"\n=== 第 {round_count} 轮 ===")
            
            # Step 2: 解析编排指令
            if plan.startswith("SUMMARY:"):
                # 编排器认为可以输出了
                final = plan[len("SUMMARY:"):].strip()
                logger.info(f"[完成] 最终输出")
                return final
            
            if plan.startswith("ASSIGN:"):
                # 解析 ASSIGN:agent_name:task
                parts = plan.split(":", 2)
                if len(parts) < 3:
                    raise ValueError(f"无效的编排指令: {plan}")
                _, target_agent, task = parts
                target_agent = target_agent.strip()
                
                # 发送任务消息
                task_msg = Message(
                    sender="orchestrator",
                    recipient=target_agent,
                    content=task.strip(),
                    message_type="task",
                    metadata={"round": round_count}
                )
                
                # 将消息发送给目标 Agent
                if target_agent in self.agents:
                    self.agents[target_agent].receive(task_msg)
                    logger.info(f"  → 派发任务给 {target_agent}: {task[:100]}...")
                    
                    # Step 3: Agent 处理并返回
                    outputs = self.agents[target_agent].process()
                    
                    # Step 4: 收集结果
                    for output in outputs:
                        result_summary = output.content[:200]
                        logger.info(f"  ← {output.sender} 返回: {result_summary}...")
                        message_queue.append(output)
                        context_history.append({
                            "role": "assistant", 
                            "content": f"[{output.sender} 完成]: {output.content}"
                        })
                    
                    # Step 5: 编排器根据结果再做下一步规划
                    context_summary = "\n".join(
                        [c["content"][:500] for c in context_history[-5:]]
                    )
                    plan = self._plan(
                        f"当前进度：已完成第 {round_count} 轮。\n"
                        f"最新结果：{outputs[-1].content[:500]}\n"
                        f"如果还有未完成的分析，继续分派。如果信息足够，输出 SUMMARY。",
                        []
                    )
                    logger.info(f"[Orchestrator] 下一步规划: {plan}")
                
                else:
                    raise ValueError(f"未知 Agent: {target_agent}")
            
            else:
                raise ValueError(f"编排器输出格式错误: {plan}")
        
        return "任务未在规定轮数内完成，请简化请求。"


# === Block 4 (python) ===
# 初始化所有组件
model = ModelClient(api_key="your-api-key")

# 创建三个专业的 Agent
researcher = ResearcherAgent("researcher", model)
analyst = AnalystAgent("analyst", model)
writer = WriterAgent("writer", model)

# 注册到编排器
orchestrator = Orchestrator(
    agents={
        "researcher": researcher,
        "analyst": analyst,
        "writer": writer
    },
    model_client=model
)

# 执行任务
result = orchestrator.run(
    "帮我分析一下2025年全球AI芯片市场格局，"
    "对比NVIDIA、AMD、华为三家公司的技术路线，"
    "最后写一个300字的市场分析摘要。"
)

print("\n最终输出：" + "-" * 40)
print(result)


# === Block 5 (python) ===
class SequentialPipeline:
    """按顺序依次执行的流水线"""
    
    def __init__(self, stages: List[BaseAgent]):
        self.stages = stages
    
    def run(self, initial_input: str) -> str:
        current = initial_input
        
        for stage in self.stages:
            logger.info(f"[Pipeline] → {stage.name} 处理中")
            
            # 发送消息
            msg = Message(
                sender="pipeline",
                recipient=stage.name,
                content=current,
                message_type="task"
            )
            stage.receive(msg)
            
            # 处理
            outputs = stage.process()
            
            # 取最后一个输出作为下一阶段的输入
            if outputs:
                current = outputs[-1].content
        
        return current


# 使用示例
pipeline = SequentialPipeline([
    ResearcherAgent("researcher", model),
    AnalystAgent("analyst", model),
    WriterAgent("writer", model)
])

result = pipeline.run("分析RISC-V架构在AI推理芯片中的应用前景。")


# === Block 6 (python) ===
class DebateOrchestrator:
    """辩论模式——多 Agent 从不同角度分析同一问题"""
    
    def __init__(self, debaters: List[BaseAgent], 
                 evaluator: BaseAgent,
                 model_client: Any,
                 max_rounds: int = 3):
        self.debaters = debaters
        self.evaluator = evaluator
        self.model = model_client
        self.max_rounds = max_rounds
    
    def run(self, question: str) -> str:
        """执行多轮辩论"""
        
        # 第一轮：各自分析
        arguments = []
        for agent in self.debaters:
            system_prompt_override = (
                f"你是 {agent.name}，请从你的专业角度分析以下问题。"
                "给出观点和数据支撑。"
            )
            
            agent.system_prompt = system_prompt_override
            msg = Message("debate", agent.name, question, "task")
            agent.receive(msg)
            outputs = agent.process()
            arguments.append({
                "agent": agent.name,
                "argument": outputs[-1].content
            })
        
        # 多轮辩论
        for round_num in range(1, self.max_rounds):
            logger.info(f"\n=== 辩论第 {round_num} 轮 ===")
            
            # 让每个 Agent 看到其他 Agent 的观点并回应
            for i, agent in enumerate(self.debaters):
                other_views = [
                    a for j, a in enumerate(arguments) if j != i
                ]
                critique_prompt = (
                    f"其他人的观点:\n"
                    + "\n".join([f"- {v['agent']}: {v['argument'][:500]}" 
                                 for v in other_views])
                    + "\n\n请针对以上观点，补充或反驳。"
                )
                
                msg = Message("debate", agent.name, critique_prompt, "task")
                agent.receive(msg)
                outputs = agent.process()
                arguments[i]["argument"] += f"\n[反驳]: {outputs[-1].content}"
        
        # 裁决者汇总
        summary_prompt = (
            f"问题: {question}\n\n"
            + "\n\n".join([
                f"### {a['agent']} 的观点:\n{a['argument']}"
                for a in arguments
            ])
            + "\n\n请综合以上观点，给出一个平衡的分析结论。"
        )
        
        msg = Message("debate", self.evaluator.name, summary_prompt, "task")
        self.evaluator.receive(msg)
        final = self.evaluator.process()
        
        return final[-1].content


# === Block 7 (python) ===
class FaultTolerantOrchestrator(Orchestrator):
    """带容错的编排器"""
    
    def __init__(self, *args, retry_count=2, fallback_agent=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.retry_count = retry_count
        self.fallback_agent = fallback_agent
    
    def _safe_execute(self, agent_name: str, task: str, 
                      retries: int = None) -> Message:
        """带重试的 Agent 执行"""
        retries = retries or self.retry_count
        
        for attempt in range(1, retries + 2):  # 首次 + 重试
            try:
                agent = self.agents[agent_name]
                msg = Message("orchestrator", agent_name, task, "task")
                agent.receive(msg)
                outputs = agent.process()
                return outputs[-1]
            
            except Exception as e:
                logger.warning(f"{agent_name} 第 {attempt} 次执行失败: {e}")
                
                if attempt <= retries:
                    # 重试时告知前次失败
                    task = f"前次执行失败 ({e})。请重新完成任务:\n{task}"
                    continue
                
                # 超过重试次数，使用 fallback
                if self.fallback_agent:
                    fallback_msg = Message(
                        "orchestrator", self.fallback_agent,
                        f"[{agent_name} 执行失败] 原始任务: {task}",
                        "task"
                    )
                    self.agents[self.fallback_agent].receive(fallback_msg)
                    return self.agents[self.fallback_agent].process()[-1]
                
                # 没有 fallback，返回错误信息
                return Message(
                    agent_name, "orchestrator",
                    f"错误: {agent_name} 在 {retries + 1} 次尝试后仍然失败: {e}",
                    "error"
                )


# === Block 8 (python) ===
class MessageRouter:
    """灵活的消息路由"""
    
    def __init__(self):
        self.routes: Dict[str, List[str]] = {}  # topic → [agent_names]
    
    def add_route(self, topic: str, agents: List[str]):
        """注册主题到 Agent 的映射"""
        self.routes[topic] = agents
    
    def route(self, message: Message) -> List[str]:
        """根据消息内容决定发给谁"""
        if message.recipient != "all":
            return [message.recipient]
        
        # 广播：根据主题关键词分发
        content_lower = message.content.lower()
        matched_agents = set()
        
        for topic, agents in self.routes.items():
            if topic.lower() in content_lower:
                matched_agents.update(agents)
        
        return list(matched_agents) if matched_agents else ["default"]


# === Block 9 (python) ===
class MonitoredOrchestrator(Orchestrator):
    """带指标监控的编排器"""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.metrics = {
            "total_tasks": 0,
            "successful_tasks": 0,
            "failed_tasks": 0,
            "total_llm_calls": 0,
            "total_tokens": 0,
            "agent_stats": {},
            "latencies": []
        }
    
    def run(self, user_request: str) -> str:
        import time
        start_time = time.time()
        
        result = super().run(user_request)
        
        self.metrics["latencies"].append(time.time() - start_time)
        self.metrics["total_tasks"] += 1
        
        logger.info(f"性能指标:")
        logger.info(f"  总耗时: {self.metrics['latencies'][-1]:.2f}s")
        logger.info(f"  LLM 调用次数: {self.metrics['total_llm_calls']}")
        logger.info(f"  成功/失败: "
                    f"{self.metrics['successful_tasks']}/"
                    f"{self.metrics['failed_tasks']}")
        
        return result


# === Block 10 (python) ===
# 混合策略：常见任务用固定流水线，复杂任务用编排器
def smart_router(user_request: str):
    TASK_PATTERNS = {
        "分析": ("research", "analyst", "writer"),  # sequential
        "对比": ("research", "analyst", "writer"),
        "写": ("writer",),                            # 单一
        "搜索": ("research",),
    }
    
    for keyword, pipeline in TASK_PATTERNS.items():
        if keyword in user_request:
            return SequentialPipeline([AGENTS[k] for k in pipeline])
    
    # 兜底：编排器动态决策
    return DynamicOrchestrator()

