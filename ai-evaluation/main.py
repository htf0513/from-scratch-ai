"""
手写 AI 评测系统
From-scratch implementation
"""

# === Block 1 (python) ===
from dataclasses import dataclass, field
from typing import Any, Optional
from datetime import datetime
import json
import uuid

@dataclass
class TestCase:
    """单个测试用例"""
    input: str                          # 输入文本
    expected_output: str = ""           # 期望输出（可选）
    metadata: dict = field(default_factory=dict)   # 附加信息
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    
    def to_dict(self):
        return {
            "id": self.id,
            "input": self.input,
            "expected_output": self.expected_output,
            "metadata": self.metadata
        }


@dataclass
class EvalResult:
    """单条评测结果"""
    test_case_id: str
    input: str
    actual_output: str
    expected_output: str = ""
    scores: dict = field(default_factory=dict)     # {"指标名": 分数}
    passed: bool = False
    error: Optional[str] = None
    latency_ms: float = 0.0
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    
    def to_dict(self):
        return {
            "test_case_id": self.test_case_id,
            "input": self.input[:200],
            "actual_output": self.actual_output[:500],
            "expected_output": self.expected_output[:500],
            "scores": self.scores,
            "passed": self.passed,
            "error": self.error,
            "latency_ms": self.latency_ms,
            "timestamp": self.timestamp
        }


@dataclass
class EvalReport:
    """评测报告"""
    results: list[EvalResult] = field(default_factory=list)
    config: dict = field(default_factory=dict)
    
    def summary(self) -> dict:
        if not self.results:
            return {"total": 0, "passed": 0, "avg_scores": {}}
        
        total = len(self.results)
        passed = sum(1 for r in self.results if r.passed)
        avg_latency = sum(r.latency_ms for r in self.results) / total
        
        # 汇总各指标平均分
        all_scores = {}
        for r in self.results:
            for k, v in r.scores.items():
                if k not in all_scores:
                    all_scores[k] = []
                all_scores[k].append(v)
        
        avg_scores = {k: sum(v)/len(v) for k, v in all_scores.items()}
        
        return {
            "total": total,
            "passed": passed,
            "pass_rate": passed / total * 100,
            "avg_scores": avg_scores,
            "avg_latency_ms": round(avg_latency, 2)
        }
    
    def to_json(self, path: str):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({
                "config": self.config,
                "summary": self.summary(),
                "results": [r.to_dict() for r in self.results]
            }, f, ensure_ascii=False, indent=2)


# === Block 2 (python) ===
import csv
import random
from pathlib import Path


class EvalDataset:
    """评测数据集管理器"""
    
    def __init__(self, name: str = "default"):
        self.name = name
        self._cases: list[TestCase] = []
    
    def add_case(self, input_text: str, expected: str = "", 
                 **metadata) -> TestCase:
        case = TestCase(
            input=input_text,
            expected_output=expected,
            metadata=metadata
        )
        self._cases.append(case)
        return case
    
    def load_json(self, path: str):
        """从 JSON 文件加载"""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        for item in data:
            self.add_case(
                input_text=item["input"],
                expected=item.get("expected", ""),
                **{k: v for k, v in item.items() 
                   if k not in ("input", "expected")}
            )
    
    def load_csv(self, path: str, input_col: str = "input", 
                 expected_col: str = "expected"):
        """从 CSV 文件加载"""
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                self.add_case(
                    input_text=row.get(input_col, ""),
                    expected=row.get(expected_col, ""),
                    **{k: v for k, v in row.items() 
                       if k not in (input_col, expected_col)}
                )
    
    def sample(self, n: int) -> list[TestCase]:
        """随机抽样 n 条"""
        return random.sample(self._cases, min(n, len(self._cases)))
    
    def __len__(self):
        return len(self._cases)
    
    def __iter__(self):
        return iter(self._cases)
    
    def to_json(self, path: str):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                [c.to_dict() for c in self._cases],
                f, ensure_ascii=False, indent=2
            )


# === Block 3 (python) ===
dataset = EvalDataset("customer-support-qa")

# 添加用例：精确匹配类
dataset.add_case(
    "退款流程是怎样的？",
    expected="用户需要在订单页面点击'申请退款'，填写退款原因后提交，客服会在1-3个工作日内审核。",
    category="refund",
    difficulty="easy"
)

# 添加用例：基于证据的判断
dataset.add_case(
    "我昨天买的鼠标键盘套装支持7天退货吗？",
    expected="根据平台规则，鼠标键盘套装属于电子产品，支持7天无理由退货，但需确保包装完好。",
    category="return_policy",
    difficulty="medium"
)

# 添加用例：需要多轮推理
dataset.add_case(
    "我是VIP会员，订单超过1000元，能否享受免运费退货？",
    expected="VIP会员可享受免费上门取件退货服务，订单金额不限。但需在签收后7天内发起申请。",
    category="return_policy",
    difficulty="hard"
)

# 添加用例：中文语义理解
dataset.add_case(
    "我怎么查物流？",
    expected='进入"我的订单"页面，点击对应订单的"查看物流"即可看到实时物流信息。',
    category="logistics",
    difficulty="easy"
)


# === Block 4 (python) ===
def generate_test_cases_by_llm(
    system_desc: str,
    categories: list[str],
    count_per_category: int = 5,
    model_api: callable = None
) -> EvalDataset:
    """用 LLM 生成评测数据集"""
    
    dataset = EvalDataset(f"auto-{system_desc[:20]}")
    
    for category in categories:
        prompt = f"""你是一个 QA 专家。请为以下系统生成 {count_per_category} 条测试用例。

系统描述：{system_desc}

测试类别：{category}

每条测试用例需要包含：
1. input：用户可能提出的问题或指令
2. expected：系统应给出的正确答案
3. difficulty：难度(easy/medium/hard)

以 JSON 数组格式输出，每个元素包含 input、expected、difficulty 三个字段。
不要输出任何额外文字。
"""
        response = model_api(prompt)
        try:
            cases = json.loads(response)
            for c in cases:
                dataset.add_case(
                    input_text=c["input"],
                    expected=c.get("expected", ""),
                    category=category,
                    difficulty=c.get("difficulty", "medium"),
                    auto_generated=True
                )
        except (json.JSONDecodeError, KeyError) as e:
            print(f"生成 {category} 测试用例失败: {e}")
    
    return dataset


# === Block 5 (python) ===
from abc import ABC, abstractmethod
import re


class Scorer(ABC):
    """评分器基类"""
    
    @abstractmethod
    def score(self, input_text: str, output: str, expected: str = "") -> dict:
        """
        返回 {"指标名": 分数, ...}
        分数范围：0.0 ~ 1.0
        """
        pass
    
    @property
    @abstractmethod
    def name(self) -> str:
        pass


# === Block 6 (python) ===
class ExactMatchScorer(Scorer):
    """精确匹配评分：输出是否完全等于期望值"""
    
    def __init__(self, case_sensitive: bool = False):
        self._case_sensitive = case_sensitive
    
    @property
    def name(self):
        return "exact_match"
    
    def score(self, input_text: str, output: str, expected: str = "") -> dict:
        if not expected:
            return {self.name: 0.0}
        
        if not self._case_sensitive:
            score = 1.0 if output.strip().lower() == expected.strip().lower() else 0.0
        else:
            score = 1.0 if output.strip() == expected.strip() else 0.0
        
        return {self.name: score}


# === Block 7 (python) ===
class KeywordCoverageScorer(Scorer):
    """检查输出中是否包含期望的关键信息"""
    
    def __init__(self, keywords: list[str] = None,
                 min_score: float = 0.0):
        self._keywords = keywords or []
        self._min_score = min_score
    
    @property
    def name(self):
        return "keyword_coverage"
    
    def score(self, input_text: str, output: str, expected: str = "") -> dict:
        # 如果没有提供关键字，从期望输出提取
        keywords = self._keywords
        if not keywords and expected:
            keywords = self._extract_keywords(expected)
        
        if not keywords:
            return {self.name: 0.0}
        
        output_lower = output.lower()
        matched = sum(1 for kw in keywords if kw.lower() in output_lower)
        score = matched / len(keywords)
        
        return {self.name: max(score, self._min_score)}
    
    def _extract_keywords(self, text: str) -> list[str]:
        """从文本提取关键词（示例：按标点切分后取名词性短语）"""
        sentences = re.split(r'[。！？，、；：\n]', text)
        keywords = []
        for s in sentences:
            s = s.strip()
            if len(s) >= 4:  # 只取长度 ≥ 4 的短语
                keywords.append(s)
        return keywords[:5]  # 最多 5 个关键点


# === Block 8 (python) ===
class SemanticSimilarityScorer(Scorer):
    """基于嵌入向量的语义相似度评分"""
    
    def __init__(self, embedding_fn: callable, threshold: float = 0.7):
        """
        embedding_fn: 接收文本返回向量的函数
        threshold: 判定为通过的阈值
        """
        self._embed = embedding_fn
        self._threshold = threshold
    
    @property
    def name(self):
        return "semantic_similarity"
    
    def score(self, input_text: str, output: str, expected: str = "") -> dict:
        if not expected:
            return {self.name: 0.0}
        
        # 计算嵌入向量
        out_vec = self._embed(output)
        exp_vec = self._embed(expected)
        
        # 余弦相似度
        similarity = self._cosine_similarity(out_vec, exp_vec)
        
        return {
            self.name: round(similarity, 4),
            f"{self.name}_passed": similarity >= self._threshold
        }
    
    def _cosine_similarity(self, a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = sum(x * x for x in a) ** 0.5
        norm_b = sum(x * x for x in b) ** 0.5
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)


# === Block 9 (python) ===
def get_embedding(text: str, api_key: str = None) -> list[float]:
    """调用嵌入 API 获取向量"""
    import requests
    
    url = "https://api.siliconflow.cn/v1/embeddings"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    data = {
        "model": "BAAI/bge-large-zh-v1.5",
        "input": text
    }
    
    resp = requests.post(url, headers=headers, json=data)
    return resp.json()["data"][0]["embedding"]


# === Block 10 (python) ===
class LLMJudgeScorer(Scorer):
    """用 LLM 作为裁判来评估输出质量"""
    
    def __init__(self, llm_api: callable, 
                 criteria: str = None,
                 model_name: str = "judge"):
        """
        llm_api: 调用 LLM 的函数，输入 prompt 返回文本
        criteria: 评估标准描述
        """
        self._llm = llm_api
        self._criteria = criteria or "回答是否准确、完整、简洁"
        self._model = model_name
    
    @property
    def name(self):
        return f"llm_judge_{self._model}"
    
    def score(self, input_text: str, output: str, expected: str = "") -> dict:
        prompt = f"""你是一个 AI 输出质量评测专家。请评估以下回答的质量。

【用户问题】
{input_text}

【AI 回答】
{output}

【期望回答】（仅供参考）
{expected}

【评估标准】
{self._criteria}

请按以下维度评分（0-100），并给出总分：
- accuracy：准确性
- completeness：完整性
- relevance：相关性
- clarity：清晰度

以 JSON 格式输出评分，不要额外文字：
{{"accuracy": 85, "completeness": 70, "relevance": 90, "clarity": 80, "total": 81, "reasoning": "简要说明"}}
"""
        response = self._llm(prompt)
        try:
            scores = json.loads(response)
            total = scores.get("total", 
                               sum(scores.get(k, 0) for k in 
                                   ["accuracy","completeness","relevance","clarity"]) / 4)
            return {
                "judge_accuracy": scores.get("accuracy", 0) / 100,
                "judge_completeness": scores.get("completeness", 0) / 100,
                "judge_relevance": scores.get("relevance", 0) / 100,
                "judge_clarity": scores.get("clarity", 0) / 100,
                self.name: total / 100,
                "judge_reasoning": scores.get("reasoning", "")
            }
        except (json.JSONDecodeError, KeyError, TypeError):
            return {self.name: 0.0, "judge_error": "parse_failed"}


# === Block 11 (python) ===
class CompositeScorer:
    """组合多个评分器，加权平均得到最终分数"""
    
    def __init__(self, scorers: list[Scorer], 
                 weights: list[float] = None,
                 pass_threshold: float = 0.6):
        self._scorers = scorers
        self._weights = weights or [1.0] * len(scorers)
        self._threshold = pass_threshold
        
        # 归一化权重
        total_w = sum(self._weights)
        self._weights = [w / total_w for w in self._weights]
    
    def evaluate(self, input_text: str, output: str, 
                 expected: str = "") -> dict:
        all_scores = {}
        weighted_sum = 0.0
        
        for scorer, weight in zip(self._scorers, self._weights):
            scores = scorer.score(input_text, output, expected)
            all_scores.update(scores)
            
            # 取每个评分器的主分数
            main_score = scores.get(scorer.name, 0)
            weighted_sum += main_score * weight
        
        all_scores["composite_score"] = round(weighted_sum, 4)
        all_scores["passed"] = weighted_sum >= self._threshold
        
        return all_scores


# === Block 12 (python) ===
import time
import concurrent.futures
from tqdm import tqdm


class EvalRunner:
    """评测运行器"""
    
    def __init__(self, model_fn: callable, scorer: CompositeScorer,
                 max_workers: int = 4, timeout: int = 60):
        """
        model_fn: 调用被评测模型，输入 prompt 返回输出
        scorer: 评分器（可以是 CompositeScorer）
        """
        self._model = model_fn
        self._scorer = scorer
        self._max_workers = max_workers
        self._timeout = timeout
    
    def _run_single(self, case: TestCase) -> EvalResult:
        """执行单条评测"""
        start = time.time()
        error = None
        output = ""
        
        try:
            output = self._model(case.input)
        except Exception as e:
            error = str(e)
        
        elapsed = (time.time() - start) * 1000  # ms
        
        if error:
            return EvalResult(
                test_case_id=case.id,
                input=case.input,
                actual_output="",
                expected_output=case.expected_output,
                scores={},
                passed=False,
                error=error,
                latency_ms=round(elapsed, 2)
            )
        
        scores = self._scorer.evaluate(
            case.input, output, case.expected_output
        )
        
        return EvalResult(
            test_case_id=case.id,
            input=case.input,
            actual_output=output,
            expected_output=case.expected_output,
            scores=scores,
            passed=scores.get("passed", False),
            latency_ms=round(elapsed, 2)
        )
    
    def run(self, dataset: EvalDataset, 
            description: str = "") -> EvalReport:
        """运行完整评测"""
        results = []
        
        # 单线程模式（调试用）
        if self._max_workers <= 1:
            for case in tqdm(dataset, desc=description):
                results.append(self._run_single(case))
        else:
            # 并发模式
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=self._max_workers
            ) as executor:
                futures = {
                    executor.submit(self._run_single, case): case
                    for case in dataset
                }
                for future in tqdm(
                    concurrent.futures.as_completed(futures),
                    total=len(futures),
                    desc=description
                ):
                    results.append(future.result(timeout=self._timeout))
        
        return EvalReport(
            results=results,
            config={
                "dataset_size": len(dataset),
                "max_workers": self._max_workers,
                "scorer_count": len(self._scorer._scorers),
                "description": description
            }
        )


# === Block 13 (python) ===
# ==================== 1. 构建数据集 ====================
dataset = EvalDataset("product-qa-v1")

# 从 JSON 加载
dataset.load_json("tests/product_qa.json")

# 或手动添加
dataset.add_case(
    "MacBook Pro 的保修期是多久？",
    expected="MacBook Pro 自购买之日起享受一年有限保修服务。",
    category="warranty"
)
dataset.add_case(
    "运费怎么计算？",
    expected="订单满 199 元包邮，不满 199 元运费 10 元。",
    category="shipping"
)
# ... 更多用例

print(f"数据集共 {len(dataset)} 条测试用例")


# ==================== 2. 配置评分器 ====================
def llm_judge(prompt: str) -> str:
    """调用 LLM 裁判"""
    # 这里用硅基流动的 API，兼容 OpenAI 接口
    import openai
    client = openai.OpenAI(
        api_key="your-api-key",
        base_url="https://api.siliconflow.cn/v1"
    )
    resp = client.chat.completions.create(
        model="Qwen/Qwen2.5-32B-Instruct",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1
    )
    return resp.choices[0].message.content


scorer = CompositeScorer(
    scorers=[
        KeywordCoverageScorer(min_score=0.3),
        LLMJudgeScorer(llm_api=llm_judge, criteria="回答必须准确，不包含错误信息"),
        SemanticSimilarityScorer(
            embedding_fn=lambda t: get_embedding(t, api_key="sk-xxx")
        )
    ],
    weights=[0.2, 0.5, 0.3],  # LLM 裁判权重最高
    pass_threshold=0.65
)


# ==================== 3. 定义被评测的模型 ====================
def my_rag_system(query: str) -> str:
    """你的 RAG 应用"""
    # 1. 检索
    docs = retrieve(query)
    # 2. 构建 prompt
    prompt = f"基于以下文档回答问题：\n{docs}\n问题：{query}"
    # 3. 调用 LLM
    client = openai.OpenAI(
        api_key="your-api-key",
        base_url="https://api.siliconflow.cn/v1"
    )
    resp = client.chat.completions.create(
        model="Qwen/Qwen2.5-7B-Instruct",
        messages=[{"role": "user", "content": prompt}]
    )
    return resp.choices[0].message.content


# ==================== 4. 运行评测 ====================
runner = EvalRunner(
    model_fn=my_rag_system,
    scorer=scorer,
    max_workers=8,
    timeout=120
)

report = runner.run(dataset, description="评测 RAG 问答系统 v1.0")

# ==================== 5. 查看结果 ====================
summary = report.summary()
print(f"结果汇总：")
print(f"  总用例数：{summary['total']}")
print(f"  通过数：{summary['passed']}/{summary['total']}")
print(f"  通过率：{summary['pass_rate']:.1f}%")
print(f"  平均延迟：{summary['avg_latency_ms']}ms")
print(f"  各指标平均分：{summary['avg_scores']}")

# 查看未通过用例
failed = [r for r in report.results if not r.passed]
print(f"\n未通过用例（共 {len(failed)} 条）：")
for r in failed[:5]:
    print(f"  - [{r.test_case_id}] {r.input[:80]}...")
    print(f"    评分：{r.scores}")


# ==================== 6. 导出报告 ====================
report.to_json("eval_results_20260506.json")


# === Block 14 (python) ===
def ab_test(model_a: callable, model_b: callable,
            dataset: EvalDataset, scorer: CompositeScorer) -> dict:
    """对比两个模型的评测结果"""
    
    runner = EvalRunner(model_a, scorer)
    report_a = runner.run(dataset, "Model A")
    
    runner = EvalRunner(model_b, scorer)
    report_b = runner.run(dataset, "Model B")
    
    summary_a = report_a.summary()
    summary_b = report_b.summary()
    
    # 逐条对比
    comparisons = []
    for ra, rb in zip(report_a.results, report_b.results):
        comparisons.append({
            "input": ra.input[:100],
            "model_a_score": ra.scores.get("composite_score", 0),
            "model_b_score": rb.scores.get("composite_score", 0),
            "a_better": ra.passed and not rb.passed,
            "b_better": rb.passed and not ra.passed
        })
    
    return {
        "model_a": summary_a,
        "model_b": summary_b,
        "comparisons": comparisons
    }


# === Block 15 (python) ===
def regression_check(old_report: EvalReport, 
                     new_report: EvalReport,
                     threshold: float = 0.1) -> list[dict]:
    """检测性能退化"""
    regressions = []
    
    old_map = {r.test_case_id: r for r in old_report.results}
    new_map = {r.test_case_id: r for r in new_report.results}
    
    for case_id, old_r in old_map.items():
        if case_id not in new_map:
            continue
        
        new_r = new_map[case_id]
        old_score = old_r.scores.get("composite_score", 0)
        new_score = new_r.scores.get("composite_score", 0)
        
        if old_score - new_score > threshold:
            regressions.append({
                "test_case_id": case_id,
                "input": old_r.input[:100],
                "old_score": old_score,
                "new_score": new_score,
                "drop": round(old_score - new_score, 4)
            })
    
    # 按下降幅度排序
    regressions.sort(key=lambda x: x["drop"], reverse=True)
    return regressions


# === Block 16 (python) ===
# eval_pipeline.py

def main():
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--threshold", type=float, default=0.7)
    parser.add_argument("--report", type=str, default="eval_report.json")
    parser.add_argument("--prev-report", type=str, default=None)
    args = parser.parse_args()
    
    # 加载数据集
    dataset = EvalDataset()
    dataset.load_json(args.dataset)
    
    # 配置评分器
    # ...
    
    # 运行评测
    report = runner.run(dataset)
    report.to_json(args.report)
    
    summary = report.summary()
    
    # 检查通过率是否达标
    pass_rate = summary["pass_rate"] / 100
    if pass_rate < args.threshold:
        print(f"❌ 通过率 {pass_rate:.1%} 低于阈值 {args.threshold:.0%}")
        exit(1)
    
    # 检查是否有退化
    if args.prev_report:
        old_report = EvalReport()
        old_report.from_json(args.prev_report)  # 需要实现 from_json
        regressions = regression_check(old_report, report)
        if regressions:
            print(f"⚠️ 发现 {len(regressions)} 条回归！")
            for r in regressions[:5]:
                print(f"  - 得分下降 {r['drop']:.2f}: {r['input'][:60]}")
    
    print(f"✅ 评测通过！通过率 {summary['pass_rate']:.1f}%")

