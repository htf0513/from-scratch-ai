"""
手写提示词优化系统
From-scratch implementation
"""

# === Block 1 (python) ===
from dataclasses import dataclass, field
from typing import Optional
from datetime import datetime
import json
import hashlib
import uuid


@dataclass
class PromptTemplate:
    """提示词模板"""
    system_prompt: str = ""
    instruction: str = ""
    examples: list[dict] = field(default_factory=list)  # [{"input":..., "output":...}]
    output_format: str = ""
    metadata: dict = field(default_factory=dict)
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    
    def to_prompt(self, user_input: str = "") -> list[dict]:
        """渲染为对话格式"""
        messages = []
        
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        
        for ex in self.examples:
            messages.append({"role": "user", "content": ex["input"]})
            messages.append({"role": "assistant", "content": ex["output"]})
        
        if self.instruction:
            instruction_text = f"{self.instruction}\n\n{user_input}" if user_input else self.instruction
            messages.append({"role": "user", "content": instruction_text})
        elif user_input:
            messages.append({"role": "user", "content": user_input})
        
        return messages
    
    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "system_prompt": self.system_prompt,
            "instruction": self.instruction,
            "examples": self.examples,
            "output_format": self.output_format,
            "metadata": self.metadata
        }
    
    @classmethod
    def from_dict(cls, data: dict):
        return cls(
            system_prompt=data.get("system_prompt", ""),
            instruction=data.get("instruction", ""),
            examples=data.get("examples", []),
            output_format=data.get("output_format", ""),
            metadata=data.get("metadata", {}),
            id=data.get("id", uuid.uuid4().hex[:12])
        )
    
    def fingerprint(self) -> str:
        """内容指纹，用于去重"""
        content = json.dumps(self.to_dict(), sort_keys=True)
        return hashlib.md5(content.encode()).hexdigest()


@dataclass
class EvalSample:
    """单条评估样本"""
    input: str
    expected_output: str = ""
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])


@dataclass
class PromptCandidate:
    """Prompt 候选方案"""
    template: PromptTemplate
    scores: dict = field(default_factory=dict)  # {"指标名": 分数}
    avg_score: float = 0.0
    eval_results: list = field(default_factory=list)
    generation_id: int = 0
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    
    @property
    def fitness(self) -> float:
        """适应度分数（用于选优）"""
        return self.avg_score


# === Block 2 (python) ===
from abc import ABC, abstractmethod
import random


class PromptComponent(ABC):
    """提示词组件定义"""
    
    @abstractmethod
    def generate(self) -> str:
        """生成该组件的内容"""
        pass
    
    @abstractmethod
    def variants(self) -> list[str]:
        """生成多个变体"""
        pass


class FixedComponent(PromptComponent):
    """固定文本，不可变"""
    
    def __init__(self, text: str):
        self._text = text
    
    def generate(self) -> str:
        return self._text
    
    def variants(self) -> list[str]:
        return [self._text]


class ChoiceComponent(PromptComponent):
    """从预定义列表中选择"""
    
    def __init__(self, choices: list[str], weights: list[float] = None):
        self._choices = choices
        self._weights = weights
    
    def generate(self) -> str:
        return random.choices(self._choices, weights=self._weights, k=1)[0]
    
    def variants(self) -> list[str]:
        return self._choices


class TemplateComponent(PromptComponent):
    """带变量的模板"""
    
    def __init__(self, template: str, 
                 variables: dict[str, list[str]] = None):
        self._template = template
        self._variables = variables or {}
    
    def generate(self) -> str:
        result = self._template
        for var, values in self._variables.items():
            result = result.replace(f"{{{var}}}", random.choice(values))
        return result
    
    def variants(self) -> list[str]:
        """展开所有变体"""
        import itertools
        
        keys = list(self._variables.keys())
        if not keys:
            return [self._template]
        
        value_lists = [self._variables[k] for k in keys]
        variants = []
        for combo in itertools.product(*value_lists):
            result = self._template
            for key, val in zip(keys, combo):
                result = result.replace(f"{{{key}}}", val)
            variants.append(result)
        
        return variants


# === Block 3 (python) ===
class ClassificationPromptSpace:
    """文本分类提示词搜索空间"""
    
    @staticmethod
    def create() -> dict:
        return {
            "system_prompt": ChoiceComponent([
                "你是一个专业的文本分类器。",
                "你是一个精确的文本分类专家。",
                "请对以下文本进行准确分类。",
                "你的任务是识别文本的类别。"
            ]),
            
            "instruction": TemplateComponent(
                "请将以下文本分类到以下类别之一：{categories}。\n"
                "只输出类别名称，不要额外解释。\n"
                "{format_instruction}",
                variables={
                    "categories": [
                        "正面、负面、中性",
                        "积极、消极、中立", 
                        "好评、差评、中评"
                    ],
                    "format_instruction": [
                        "输出格式：{类别名}",
                        "直接输出类别即可",
                        "示例：正面"
                    ]
                }
            ),
            
            "output_format": ChoiceComponent([
                "只输出类别名",
                "输出类别名 + 置信度",
                "输出 JSON: {\"category\": \"...\"}"
            ]),
            
            "examples": [
                {"input": "这个产品太棒了！", "output": "正面"},
                {"input": "质量很差，不推荐。", "output": "负面"}
            ]
        }


# === Block 4 (python) ===
import copy


class PromptMutator:
    """Prompt 变异器"""
    
    def __init__(self, search_space: dict):
        """
        search_space: {
            "system_prompt": PromptComponent,
            "instruction": PromptComponent,
            "output_format": PromptComponent,
            ...
        }
        """
        self._space = search_space
    
    def random_sample(self) -> PromptTemplate:
        """生成随机 Prompt"""
        template = PromptTemplate()
        for comp_name, component in self._space.items():
            if isinstance(component, PromptComponent):
                setattr(template, comp_name, component.generate())
            elif comp_name == "examples" and isinstance(component, list):
                template.examples = component
        return template
    
    def mutate(self, parent: PromptTemplate, 
               mutation_rate: float = 0.3) -> PromptTemplate:
        """对指定 Prompt 进行变异"""
        child = copy.deepcopy(parent)
        
        for comp_name, component in self._space.items():
            if not isinstance(component, PromptComponent):
                continue
            
            # 以 mutation_rate 概率变异该组件
            if random.random() < mutation_rate:
                variants = component.variants()
                if len(variants) > 1:
                    # 选一个不同于当前的变体
                    current = getattr(parent, comp_name, "")
                    available = [v for v in variants if v != current]
                    if available:
                        setattr(child, comp_name, random.choice(available))
                    else:
                        setattr(child, comp_name, random.choice(variants))
        
        child.id = uuid.uuid4().hex[:12]
        return child
    
    def crossover(self, parent_a: PromptTemplate, 
                  parent_b: PromptTemplate) -> PromptTemplate:
        """交叉：从两个父代各取部分组件"""
        child = copy.deepcopy(parent_a)
        
        for comp_name in self._space:
            if isinstance(self._space[comp_name], PromptComponent):
                # 50% 概率从 parent_b 继承
                if random.random() < 0.5:
                    setattr(child, comp_name, 
                            getattr(parent_b, comp_name, ""))
        
        child.id = uuid.uuid4().hex[:12]
        return child


# === Block 5 (python) ===
class PromptEvaluator:
    """Prompt 效果评估器"""
    
    def __init__(self, model_fn: callable, 
                 samples: list[EvalSample],
                 scoring_fn: callable = None):
        """
        model_fn: 调用 LLM 的函数，接收 messages 返回文本
        samples: 评测样本
        scoring_fn: 评分函数，接收 (input, output, expected) 返回 0-1 分数
        """
        self._model = model_fn
        self._samples = samples
        self._scoring = scoring_fn or self._default_scoring
    
    def _default_scoring(self, output: str, expected: str) -> float:
        """默认评分：精确匹配（可替换为语义相似度等）"""
        return 1.0 if output.strip() == expected.strip() else 0.0
    
    def evaluate(self, prompt: PromptTemplate) -> PromptCandidate:
        """评估一个 Prompt 在所有样本上的表现"""
        results = []
        scores = []
        
        for sample in self._samples:
            try:
                messages = prompt.to_prompt(sample.input)
                output = self._model(messages)
                
                score = self._scoring(output, sample.expected_output)
                scores.append(score)
                
                results.append({
                    "input": sample.input,
                    "output": output,
                    "expected": sample.expected_output,
                    "score": score
                })
            except Exception as e:
                scores.append(0.0)
                results.append({
                    "input": sample.input,
                    "output": "",
                    "expected": sample.expected_output,
                    "score": 0.0,
                    "error": str(e)
                })
        
        avg_score = sum(scores) / len(scores) if scores else 0.0
        
        return PromptCandidate(
            template=prompt,
            scores={"accuracy": avg_score},
            avg_score=avg_score,
            eval_results=results
        )


# === Block 6 (python) ===
class MultiMetricEvaluator:
    """多维度评估器"""
    
    def __init__(self, model_fn: callable, samples: list[EvalSample]):
        self._model = model_fn
        self._samples = samples
    
    def evaluate_all(self, prompt: PromptTemplate,
                     output_cache: dict = None) -> PromptCandidate:
        """从多个维度评估 Prompt"""
        
        candidate = PromptCandidate(template=prompt)
        all_outputs = {}
        all_scores = {"accuracy": [], "completeness": [], 
                      "conciseness": [], "consistency": []}
        
        for sample in self._samples:
            # 执行推理
            cache_key = f"{prompt.fingerprint()}:{sample.input}"
            if output_cache and cache_key in output_cache:
                output = output_cache[cache_key]
            else:
                messages = prompt.to_prompt(sample.input)
                output = self._model(messages)
                if output_cache is not None:
                    output_cache[cache_key] = output
            
            all_outputs[sample.id] = output
            
            # 各维度评分
            all_scores["accuracy"].append(
                self._score_accuracy(output, sample.expected_output)
            )
            all_scores["completeness"].append(
                self._score_completeness(output, sample.expected_output)
            )
            all_scores["conciseness"].append(
                self._score_conciseness(output)
            )
        
        # 一致性：同一输入重复运行
        if self._samples:
            repeat_sample = self._samples[0]
            outputs = []
            for _ in range(3):
                out = self._model(prompt.to_prompt(repeat_sample.input))
                outputs.append(out)
            all_scores["consistency"] = [self._score_consistency(outputs)]
        
        # 汇总
        final_scores = {}
        for metric, values in all_scores.items():
            if values:
                final_scores[metric] = round(sum(values)/len(values), 4)
        
        # 综合分数（加权平均）
        weights = {"accuracy": 0.4, "completeness": 0.3,
                   "conciseness": 0.15, "consistency": 0.15}
        composite = sum(
            final_scores.get(k, 0) * w for k, w in weights.items()
        )
        final_scores["composite"] = round(composite, 4)
        
        candidate.scores = final_scores
        candidate.avg_score = composite
        
        return candidate
    
    def _score_accuracy(self, output: str, expected: str) -> float:
        """准确度评分"""
        if not expected:
            return 1.0  # 无期望值时不扣分
        return 1.0 if output.strip() == expected.strip() else 0.0
    
    def _score_completeness(self, output: str, expected: str) -> float:
        """完整性：关键信息覆盖度"""
        if not expected:
            return 1.0
        key_terms = self._extract_key_terms(expected)
        if not key_terms:
            return 1.0
        matched = sum(1 for t in key_terms if t.lower() in output.lower())
        return matched / len(key_terms)
    
    def _score_conciseness(self, output: str) -> float:
        """简洁度：越简短分越高"""
        length = len(output)
        if length <= 50:
            return 1.0
        elif length <= 200:
            return 1.0 - (length - 50) * 0.001
        else:
            return max(0.5, 1.0 - (length - 200) * 0.0005)
    
    def _score_consistency(self, outputs: list[str]) -> float:
        """一致性：多次输出的一致性"""
        if len(outputs) < 2:
            return 1.0
        # 简单版本：两两比较是否相同
        same = sum(1 for i in range(len(outputs)) 
                   for j in range(i+1, len(outputs))
                   if outputs[i].strip() == outputs[j].strip())
        total = len(outputs) * (len(outputs) - 1) / 2
        return same / total if total > 0 else 1.0
    
    def _extract_key_terms(self, text: str) -> list[str]:
        """从期望输出提取关键术语"""
        import re
        sentences = re.split(r'[。，、；：！？\n]', text)
        terms = [s.strip() for s in sentences if len(s.strip()) >= 3]
        return terms[:5]


# === Block 7 (python) ===
class RandomSearch:
    """随机搜索：最简单的 Baseline"""
    
    def __init__(self, mutator: PromptMutator, 
                 evaluator: PromptEvaluator):
        self._mutator = mutator
        self._evaluator = evaluator
    
    def optimize(self, iterations: int = 50) -> list[PromptCandidate]:
        candidates = []
        
        for i in range(iterations):
            prompt = self._mutator.random_sample()
            candidate = self._evaluator.evaluate(prompt)
            candidate.generation_id = i
            candidates.append(candidate)
            
            print(f"[{i+1}/{iterations}] score={candidate.avg_score:.4f}")
        
        return candidates


# === Block 8 (python) ===
class GeneticSearch:
    """遗传算法搜索"""
    
    def __init__(self, mutator: PromptMutator,
                 evaluator: PromptEvaluator,
                 population_size: int = 20,
                 elite_ratio: float = 0.2,
                 mutation_rate: float = 0.3,
                 crossover_rate: float = 0.3):
        self._mutator = mutator
        self._evaluator = evaluator
        self._pop_size = population_size
        self._elite_count = max(1, int(population_size * elite_ratio))
        self._mut_rate = mutation_rate
        self._cross_rate = crossover_rate
    
    def _init_population(self) -> list[PromptCandidate]:
        """初始化种群"""
        population = []
        for _ in range(self._pop_size):
            prompt = self._mutator.random_sample()
            candidate = self._evaluator.evaluate(prompt)
            population.append(candidate)
        return population
    
    def _select_parents(self, population: list[PromptCandidate]) -> list:
        """锦标赛选择：选 Top-K"""
        sorted_pop = sorted(population, key=lambda c: c.fitness, reverse=True)
        return sorted_pop[:max(2, self._pop_size // 2)]
    
    def _evolve(self, parents: list[PromptCandidate]) -> list[PromptCandidate]:
        """从父代产生下一代"""
        next_gen = []
        
        # 精英保留
        elites = sorted(parents, key=lambda c: c.fitness, reverse=True)
        next_gen.extend(elites[:self._elite_count])
        
        # 需要补充的数量
        needed = self._pop_size - len(next_gen)
        
        for _ in range(needed):
            if random.random() < self._cross_rate and len(parents) >= 2:
                # 交叉
                a, b = random.sample(parents[:10], 2)
                child_prompt = self._mutator.crossover(
                    a.template, b.template
                )
            else:
                # 变异
                parent = random.choice(parents[:10])
                child_prompt = self._mutator.mutate(
                    parent.template, self._mut_rate
                )
            
            candidate = self._evaluator.evaluate(child_prompt)
            next_gen.append(candidate)
        
        return next_gen[:self._pop_size]
    
    def optimize(self, generations: int = 10) -> dict:
        """执行多代优化"""
        population = self._init_population()
        
        history = []
        best_overall = None
        
        for gen in range(generations):
            # 找到当前代最优
            best = max(population, key=lambda c: c.fitness)
            avg = sum(c.fitness for c in population) / len(population)
            
            if best_overall is None or best.fitness > best_overall.fitness:
                best_overall = best
            
            history.append({
                "generation": gen,
                "best_score": best.fitness,
                "avg_score": avg,
                "best_prompt": best.template.to_dict()
            })
            
            print(f"[Gen {gen+1}/{generations}] "
                  f"best={best.fitness:.4f} avg={avg:.4f}")
            
            if gen < generations - 1:
                parents = self._select_parents(population)
                population = self._evolve(parents)
        
        return {
            "best_candidate": best_overall,
            "history": history,
            "population": population
        }


# === Block 9 (python) ===
class BeamSearch:
    """束搜索：从初始 Prompt 开始，每次选 Top-K 展开"""
    
    def __init__(self, mutator: PromptMutator,
                 evaluator: PromptEvaluator,
                 beam_width: int = 5,
                 expansions_per_candidate: int = 5):
        self._mutator = mutator
        self._evaluator = evaluator
        self._beam = beam_width
        self._expansions = expansions_per_candidate
    
    def _expand(self, candidate: PromptCandidate) -> list[PromptCandidate]:
        """从一个候选展开多个新候选"""
        children = []
        for _ in range(self._expansions):
            mutated = self._mutator.mutate(candidate.template)
            child = self._evaluator.evaluate(mutated)
            children.append(child)
        return children
    
    def optimize(self, steps: int = 20, 
                 initial_prompt: PromptTemplate = None) -> dict:
        """束搜索优化"""
        if initial_prompt:
            current = self._evaluator.evaluate(initial_prompt)
        else:
            current = self._evaluator.evaluate(
                self._mutator.random_sample()
            )
        
        beam = [current]
        history = [{"step": 0, "best": current.fitness, 
                    "beam_mean": current.fitness}]
        
        for step in range(steps):
            # 从 Beam 中每个候选展开
            all_candidates = []
            for cand in beam:
                all_candidates.extend(self._expand(cand))
            
            # 按分数排序，保留 Top-K
            all_candidates.sort(key=lambda c: c.fitness, reverse=True)
            beam = all_candidates[:self._beam]
            
            best = beam[0]
            mean = sum(c.fitness for c in beam) / len(beam)
            
            history.append({
                "step": step + 1,
                "best": best.fitness,
                "beam_mean": mean,
                "best_prompt": best.template.to_dict()
            })
            
            print(f"[Step {step+1}/{steps}] "
                  f"best={best.fitness:.4f} beam_mean={mean:.4f}")
        
        return {
            "best_candidate": beam[0],
            "history": history,
            "final_beam": beam
        }


# === Block 10 (python) ===
# ==================== 1. 准备评测样本 ====================
samples = [
    EvalSample(input="这家餐厅的服务非常好，上菜速度快。", 
               expected_output="正面"),
    EvalSample(input="太难吃了，等了一个小时才上菜。", 
               expected_output="负面"),
    EvalSample(input="一般般吧，没什么特别的。", 
               expected_output="中性"),
    EvalSample(input="产品质量超出预期，会回购。", 
               expected_output="正面"),
    EvalSample(input="客服态度恶劣，再也不来了。", 
               expected_output="负面"),
    EvalSample(input="价格适中，质量还可以。", 
               expected_output="中性"),
    EvalSample(input="包装精美，礼物送人很合适。", 
               expected_output="正面"),
    EvalSample(input="用了三天就坏了，质量堪忧。", 
               expected_output="负面"),
    EvalSample(input="还没用，等用了再评价。", 
               expected_output="中性"),
    EvalSample(input="功能齐全，操作简单，推荐购买。", 
               expected_output="正面"),
]

print(f"评测样本数：{len(samples)}")


# ==================== 2. 定义 LLM 调用 ====================
def call_llm(messages: list[dict]) -> str:
    """调用 LLM API"""
    from openai import OpenAI
    
    client = OpenAI(
        api_key="your-api-key",
        base_url="https://api.siliconflow.cn/v1"
    )
    
    resp = client.chat.completions.create(
        model="Qwen/Qwen2.5-7B-Instruct",
        messages=messages,
        temperature=0.1,
        max_tokens=100
    )
    return resp.choices[0].message.content.strip()


# ==================== 3. 定义搜索空间 ====================
search_space = ClassificationPromptSpace.create()

# ==================== 4. 构建优化器 ====================
mutator = PromptMutator(search_space)
evaluator = PromptEvaluator(model_fn=call_llm, samples=samples)

optimizer = GeneticSearch(
    mutator=mutator,
    evaluator=evaluator,
    population_size=20,
    elite_ratio=0.2,
    mutation_rate=0.3,
    crossover_rate=0.3
)

# ==================== 5. 开始优化 ====================
result = optimizer.optimize(generations=8)

best = result["best_candidate"]
print(f"\n{'='*50}")
print(f"优化完成！")
print(f"最优分数：{best.fitness:.4f}")
print(f"最优 Prompt：")
print(f"  System: {best.template.system_prompt}")
print(f"  Instruction: {best.template.instruction}")
print(f"  格式要求：{best.template.output_format}")
print(f"  各维度评分：{best.scores}")

# ==================== 6. 查看历史趋势 ====================
print(f"\n优化历史：")
for h in result["history"]:
    gen = h["generation"]
    print(f"  第 {gen+1} 代: 最优={h['best_score']:.4f} 平均={h['avg_score']:.4f}")


# === Block 11 (python) ===
class AdaptiveGeneticSearch(GeneticSearch):
    """带自适应变异率的遗传搜索"""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._initial_mut_rate = self._mut_rate
    
    def optimize(self, generations: int = 10) -> dict:
        population = self._init_population()
        history = []
        best_overall = None
        
        for gen in range(generations):
            # 衰减变异率
            progress = gen / generations
            self._mut_rate = self._initial_mut_rate * (1 - progress * 0.5)
            
            best = max(population, key=lambda c: c.fitness)
            if best_overall is None or best.fitness > best_overall.fitness:
                best_overall = best
            
            history.append({...})
            
            if gen < generations - 1:
                parents = self._select_parents(population)
                population = self._evolve(parents)
        
        return {"best_candidate": best_overall, "history": history, ...}


# === Block 12 (python) ===
def should_early_stop(history: list[dict], 
                      patience: int = 3, 
                      min_improvement: float = 0.01) -> bool:
    """判断是否可以早停"""
    if len(history) < patience + 1:
        return False
    
    recent = history[-patience:]
    best_scores = [h["best_score"] for h in recent]
    
    # 最近 patience 代没有显著提升
    improvement = max(best_scores) - min(best_scores)
    return improvement < min_improvement


# === Block 13 (python) ===
class ExampleSelector:
    """自动选择最优的 Few-shot 示例组合"""
    
    def __init__(self, pool: list[dict],  # [{"input":..., "output":...}]
                 max_examples: int = 3):
        self._pool = pool
        self._max = max_examples
    
    def select(self, evaluator: PromptEvaluator,
               base_prompt: PromptTemplate) -> list[dict]:
        """贪心选择最有帮助的示例"""
        selected = []
        remaining = list(self._pool)
        best_score = 0.0
        
        for _ in range(self._max):
            best_example = None
            best_new_score = best_score
            
            for example in remaining:
                candidate = copy.deepcopy(base_prompt)
                candidate.examples = selected + [example]
                candidate_result = evaluator.evaluate(candidate)
                score = candidate_result.avg_score
                
                if score > best_new_score:
                    best_new_score = score
                    best_example = example
            
            if best_example and best_new_score > best_score:
                selected.append(best_example)
                remaining.remove(best_example)
                best_score = best_new_score
            else:
                break  # 加示例没提升就停
        
        return selected


# === Block 14 (python) ===
class AdversarialSampleGenerator:
    """生成对抗样本来暴露 Prompt 的弱点"""
    
    def __init__(self, llm_fn: callable):
        self._llm = llm_fn
    
    def generate(self, prompt: PromptTemplate, 
                 current_samples: list[EvalSample],
                 count: int = 5) -> list[EvalSample]:
        """生成容易出错的测试样本"""
        
        sample_descriptions = "\n".join(
            f"- 输入: {s.input} 期望: {s.expected_output}"
            for s in current_samples[:10]
        )
        
        gen_prompt = f"""你是 Prompt 压力测试专家。分析以下 Prompt，找出它可能出错的情况。

当前 Prompt System：
{prompt.system_prompt}

当前 Instruction：
{prompt.instruction}

已有的测试样本：
{sample_descriptions}

请生成 {count} 个"对抗性"测试样本——即当前 Prompt 可能难以正确处理的输入。
考虑：边界情况、歧义表述、否定句式、特殊领域术语等。

以 JSON 格式输出，每条包含 input 和 expected_output：
[{{"input": "...", "expected_output": "..."}}]
"""
        response = self._llm([{"role": "user", "content": gen_prompt}])
        
        try:
            raw_samples = json.loads(response)
            return [EvalSample(input=s["input"], 
                              expected_output=s["expected_output"])
                    for s in raw_samples]
        except (json.JSONDecodeError, KeyError):
            return []


# === Block 15 (python) ===
class PromptOptimizationPipeline:
    """完整的 Prompt 优化管线"""
    
    def __init__(self, model_fn: callable, 
                 search_space: dict,
                 seed_samples: list[EvalSample]):
        self._model = model_fn
        self._space = search_space
        self._samples = list(seed_samples)
        
        self._mutator = PromptMutator(search_space)
        self._evaluator = PromptEvaluator(model_fn, self._samples)
    
    def run(self, strategy: str = "genetic", 
            generations: int = 10,
            beam_width: int = 5,
            add_adversarial: bool = False,
            optimize_examples: bool = False,
            example_pool: list[dict] = None) -> dict:
        """执行完整优化"""
        
        history = {"optimization": [], "samples_added": 0}
        
        # 选择搜索策略
        if strategy == "genetic":
            optimizer = GeneticSearch(
                self._mutator, self._evaluator,
                population_size=20,
                mutation_rate=0.3
            )
            result = optimizer.optimize(generations)
        elif strategy == "beam":
            optimizer = BeamSearch(
                self._mutator, self._evaluator,
                beam_width=beam_width
            )
            result = optimizer.optimize(steps=generations)
        else:
            optimizer = RandomSearch(self._mutator, self._evaluator)
            candidates = optimizer.optimize(iterations=generations)
            result = {
                "best_candidate": max(candidates, key=lambda c: c.fitness),
                "history": [{"generation": i, "best_score": c.fitness, "avg_score": c.fitness} 
                           for i, c in enumerate(candidates)]
            }
        
        history["optimization"] = result["history"]
        best = result["best_candidate"]
        
        # 对抗样本增强
        if add_adversarial:
            adv_gen = AdversarialSampleGenerator(self._model)
            new_samples = adv_gen.generate(best.template, self._samples)
            self._samples.extend(new_samples)
            history["samples_added"] = len(new_samples)
            history["adversarial_samples"] = [
                {"input": s.input, "expected": s.expected_output}
                for s in new_samples
            ]
        
        # Few-shot 示例优化
        if optimize_examples and example_pool:
            selector = ExampleSelector(example_pool)
            best_examples = selector.select(self._evaluator, best.template)
            best.template.examples = best_examples
            # 重新评估
            result_after = self._evaluator.evaluate(best.template)
            if result_after.fitness > best.fitness:
                best = result_after
                history["example_improvement"] = result_after.fitness - best.fitness
        
        return {
            "best_candidate": best,
            "history": history,
            "final_samples": len(self._samples),
            "total_calls": len(history["optimization"]) * 20  # 估算
        }


# === Block 16 (python) ===
# 初始化管线
pipeline = PromptOptimizationPipeline(
    model_fn=call_llm,
    search_space=search_space,
    seed_samples=samples
)

# 执行优化
final_result = pipeline.run(
    strategy="genetic",
    generations=12,
    add_adversarial=True,
    optimize_examples=True,
    example_pool=[
        {"input": "非常满意", "output": "正面"},
        {"input": "极其失望", "output": "负面"},
        {"input": "还行吧", "output": "中性"},
        {"input": "强烈推荐", "output": "正面"},
        {"input": "太差了", "output": "负面"},
    ]
)

# 输出最优结果
best = final_result["best_candidate"]
print(f"最优综合分数：{best.fitness:.4f}")
print(f"最优 Prompt：")
print(f"  [System] {best.template.system_prompt}")
print(f"  [Instruction] {best.template.instruction}")
print(f"  [Examples] {len(best.template.examples)} 条")
print(f"  [各维度] {best.scores}")

# 预览效果
test_inputs = [
    "维修服务很及时，师傅态度好",
    "比预期的差很多，不推荐",
    "普普通通吧"
]
print(f"\n效果预览：")
for inp in test_inputs:
    messages = best.template.to_prompt(inp)
    output = call_llm(messages)
    print(f"  输入：{inp}")
    print(f"  输出：{output}")
    print()


# === Block 17 (python) ===
# 成本估算示例
avg_samples = 30
pop_size = 20
generations = 10
cost_per_call = 0.001  # 假设每次推理 $0.001

total_calls = avg_samples * pop_size * generations
estimated_cost = total_calls * cost_per_call

print(f"预计调用数：{total_calls}")
print(f"预计成本：${estimated_cost:.2f}")
# 30 × 20 × 10 = 6000 次调用 × $0.001 = $6

