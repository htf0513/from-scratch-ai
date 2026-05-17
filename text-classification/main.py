"""
手写 AI 文本分类系统
From-scratch implementation
"""

# === Block 1 (python) ===
import json
from typing import List, Dict, Optional
from openai import OpenAI

class ZeroShotClassifier:
    """基于 Prompt 模板的 Zero-Shot 文本分类器"""
    
    def __init__(self, api_key: str, base_url: str = None, model: str = "deepseek-chat"):
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model
    
    def _build_prompt(self, text: str, labels: List[str], 
                      template: str = "default") -> str:
        """构造分类提示模板"""
        labels_str = "、".join(labels)
        
        templates = {
            "default": (
                f"请将以下文本分类到以下类别之一：{labels_str}\n\n"
                f"文本：{text}\n\n"
                f"请只输出类别名称，不要输出其他内容："
            ),
            "detailed": (
                f"你是一个文本分类专家。请分析以下文本，并将其归类到下面指定的类别中。\n\n"
                f"可选类别：{labels_str}\n\n"
                f"文本：\"{text}\"\n\n"
                f"请先给出你的分类理由（一句话），然后输出类别名称，格式为：\n"
                f"理由：...\n"
                f"类别：[类别名称]"
            ),
            "json": (
                f"请对以下文本进行分类。\n\n"
                f"类别选项：{json.dumps(labels, ensure_ascii=False)}\n"
                f"文本：{text}\n\n"
                f"请以JSON格式返回："
                f"{{\"category\": \"类别名称\", \"confidence\": \"高/中/低\"}}"
            )
        }
        return templates.get(template, templates["default"])
    
    def classify(self, text: str, labels: List[str], 
                 template: str = "default") -> Dict:
        """对单条文本进行分类"""
        prompt = self._build_prompt(text, labels, template)
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=128
        )
        
        result = response.choices[0].message.content.strip()
        
        # 尝试解析JSON格式
        if template == "json":
            try:
                return json.loads(result)
            except json.JSONDecodeError:
                pass
        
        # 尝试从结果中提取合法类别
        for label in labels:
            if label in result:
                return {"category": label, "raw_output": result}
        
        return {"category": result, "raw_output": result}


# === Block 2 (python) ===
from transformers import pipeline
import numpy as np
from typing import List, Dict

class EntailmentZeroShotClassifier:
    """基于蕴含推理的 Zero-Shot 分类器"""
    
    def __init__(self, model_name: str = "facebook/bart-large-mnli"):
        print(f"正在加载模型：{model_name}")
        self.classifier = pipeline(
            "zero-shot-classification",
            model=model_name
        )
    
    def classify(self, text: str, labels: List[str], 
                 hypothesis_template: str = "这个文本是关于 {} 的。") -> Dict:
        """
        对文本进行 Zero-Shot 分类
        
        Args:
            text: 待分类文本
            labels: 候选类别列表
            hypothesis_template: 假设模板，{} 将被替换为类别名
        """
        result = self.classifier(
            text,
            labels,
            hypothesis_template=hypothesis_template,
            multi_label=False
        )
        
        return {
            "text": text,
            "labels": result["labels"],
            "scores": result["scores"],
            "top_label": result["labels"][0],
            "top_score": float(result["scores"][0])
        }
    
    def classify_multi_label(self, text: str, labels: List[str],
                              threshold: float = 0.5) -> Dict:
        """多标签分类，返回所有得分超过阈值的类别"""
        result = self.classifier(
            text,
            labels,
            multi_label=True
        )
        
        selected = [
            (label, score) 
            for label, score in zip(result["labels"], result["scores"])
            if score >= threshold
        ]
        
        return {
            "text": text,
            "all_labels": result["labels"],
            "all_scores": result["labels"],
            "selected": selected
        }


# === Block 3 (python) ===
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Tuple

def diversity_sample(texts: List[str], n: int, 
                     model_name: str = "all-MiniLM-L6-v2") -> List[int]:
    """
    基于最大多样性策略选择 n 个示例
    
    使用贪心算法：每次选取与已选样本平均相似度最低的样本，
    确保示例覆盖不同写作风格和内容模式
    """
    model = SentenceTransformer(model_name)
    embeddings = model.encode(texts)
    sim_matrix = cosine_similarity(embeddings)
    
    selected = [0]  # 从第一个样本开始
    remaining = list(range(1, len(texts)))
    
    while len(selected) < n and remaining:
        # 计算每个剩余样本与已选样本的平均相似度
        avg_sims = []
        for idx in remaining:
            sims = [sim_matrix[idx][s] for s in selected]
            avg_sims.append(np.mean(sims))
        
        # 选取平均相似度最低的样本（多样性最大）
        best_idx = remaining[np.argmin(avg_sims)]
        selected.append(best_idx)
        remaining.remove(best_idx)
    
    return selected[:n]


def cluster_sample(texts: List[str], labels: List[str], 
                   n_per_class: int = 2) -> List[int]:
    """聚类中心采样：每类选取距离中心最近的 n_per_class 个样本"""
    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = model.encode(texts)
    
    unique_labels = list(set(labels))
    selected_indices = []
    
    for label in unique_labels:
        # 获取该类别的样本索引
        class_indices = [i for i, l in enumerate(labels) if l == label]
        class_embeddings = embeddings[class_indices]
        
        # 计算聚类中心
        center = np.mean(class_embeddings, axis=0)
        
        # 计算每个样本到中心的距离
        distances = np.linalg.norm(class_embeddings - center, axis=1)
        
        # 选取距离最近的 n_per_class 个
        nearest = np.argsort(distances)[:n_per_class]
        selected_indices.extend([class_indices[i] for i in nearest])
    
    return selected_indices


def hard_sample(texts: List[str], base_classifier, labels: List[str],
                n: int = 3) -> List[int]:
    """困难样本采样：选取模型最不确定的样本"""
    scores = []
    for text in texts:
        result = base_classifier.classify(text, labels)
        score = result.get("top_score", 0)
        scores.append(score)
    
    # 置信度最低的 n 个样本
    hardest = np.argsort(scores)[:n]
    return hardest.tolist()


# === Block 4 (python) ===
from typing import List, Dict, Tuple, Optional
from openai import OpenAI

class FewShotClassifier:
    """基于 ICL 的 Few-Shot 文本分类器"""
    
    def __init__(self, client: OpenAI, model: str = "deepseek-chat"):
        self.client = client
        self.model = model
        self.example_store = {}
    
    def add_examples(self, texts: List[str], labels: List[str]):
        """批量添加标注样本到示例库"""
        for text, label in zip(texts, labels):
            if label not in self.example_store:
                self.example_store[label] = []
            self.example_store[label].append(text)
    
    def clear_examples(self):
        """清空示例库"""
        self.example_store = {}
    
    def _build_prompt(self, text: str, labels: List[str],
                       examples_per_class: int = 2,
                       include_reasoning: bool = False) -> Tuple[str, int]:
        """构造 Few-Shot 提示，返回提示文本和使用的示例数"""
        prompt_parts = []
        prompt_parts.append("你是一个专业的文本分类系统。")
        prompt_parts.append("以下是几个分类示例，请学习其中的分类规则：\n")
        
        example_count = 0
        for label in labels:
            if label in self.example_store:
                selected = self.example_store[label][:examples_per_class]
                for ex in selected:
                    if include_reasoning:
                        prompt_parts.append(
                            f"文本：{ex}\n分析：这条文本属于{label}\n"
                            f"类别：{label}\n"
                        )
                    else:
                        prompt_parts.append(f"文本：{ex}\n类别：{label}\n")
                    example_count += 1
        
        prompt_parts.append("\n现在请分类以下文本（只输出类别名称）：")
        prompt_parts.append(f"文本：{text}\n类别：")
        
        return "\n".join(prompt_parts), example_count
    
    def classify(self, text: str, labels: List[str],
                 examples_per_class: int = 2,
                 include_reasoning: bool = False) -> Dict:
        """
        对文本进行 Few-Shot 分类
        
        Returns:
            {"category": "分类结果", "examples_used": 使用示例数}
        """
        prompt, example_count = self._build_prompt(
            text, labels, examples_per_class, include_reasoning
        )
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=64
        )
        
        result = response.choices[0].message.content.strip()
        
        # 映射到合法类别
        for label in labels:
            if label in result:
                return {"category": label, "examples_used": example_count}
        
        return {"category": result, "examples_used": example_count}


# === Block 5 (python) ===
class DynamicFewShotClassifier(FewShotClassifier):
    """动态 Few-Shot 分类器：根据输入文本动态选择最相关示例"""
    
    def __init__(self, client, model="deepseek-chat", 
                 embed_model="all-MiniLM-L6-v2"):
        super().__init__(client, model)
        from sentence_transformers import SentenceTransformer
        self.embedder = SentenceTransformer(embed_model)
        self.all_texts = []
        self.all_labels = []
    
    def add_examples(self, texts, labels):
        """保存所有标注样本和对应的嵌入向量"""
        super().add_examples(texts, labels)
        self.all_texts.extend(texts)
        self.all_labels.extend(labels)
        # 预计算所有文本的嵌入
        self._embeddings = self.embedder.encode(self.all_texts)
    
    def _select_examples(self, text: str, labels: List[str],
                          n_per_class: int = 1) -> Tuple[List[str], List[str]]:
        """为输入文本动态选择最相关的示例"""
        query_emb = self.embedder.encode([text])
        similarities = cosine_similarity(query_emb, self._embeddings)[0]
        
        selected_texts, selected_labels = [], []
        for label in labels:
            # 找到该类别且与输入最相似的样本
            label_indices = [
                i for i, l in enumerate(self.all_labels) if l == label
            ]
            if not label_indices:
                continue
            # 选取相似度最高的样本
            label_sims = [(i, similarities[i]) for i in label_indices]
            label_sims.sort(key=lambda x: x[1], reverse=True)
            for idx, _ in label_sims[:n_per_class]:
                selected_texts.append(self.all_texts[idx])
                selected_labels.append(label)
        
        return selected_texts, selected_labels
    
    def classify(self, text, labels, examples_per_class=1, **kwargs):
        # 动态选择示例
        selected_texts, selected_labels = self._select_examples(
            text, labels, examples_per_class
        )
        # 使用选择的示例进行分类
        self.example_store = {}
        self.add_examples(selected_texts, selected_labels)
        return super().classify(text, labels, examples_per_class, **kwargs)


# === Block 6 (python) ===
import asyncio
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import pandas as pd
import time
from typing import List, Dict, Callable

class BatchClassificationEngine:
    """批量文本分类引擎，支持并发和断点续传"""
    
    def __init__(self, classify_fn: Callable, max_workers: int = 5,
                 retry_count: int = 2):
        """
        Args:
            classify_fn: 分类函数，接收 (text, labels) 参数
            max_workers: 并发线程数
            retry_count: 失败重试次数
        """
        self.classify_fn = classify_fn
        self.max_workers = max_workers
        self.retry_count = retry_count
    
    def classify_batch(self, texts: List[str], labels: List[str],
                       show_progress: bool = True) -> List[Dict]:
        """批量分类，支持自动重试"""
        results = [None] * len(texts)
        iterator = tqdm(range(len(texts)), desc="分类中") if show_progress else range(len(texts))
        
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            # 提交所有任务
            future_to_idx = {}
            for i, text in enumerate(texts):
                future = executor.submit(self._classify_with_retry, 
                                        text, labels, self.retry_count)
                future_to_idx[future] = i
            
            # 收集结果
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                try:
                    results[idx] = future.result()
                except Exception as e:
                    results[idx] = {"error": str(e), "text": texts[idx]}
        
        return results
    
    def _classify_with_retry(self, text: str, labels: List[str],
                              retries: int) -> Dict:
        """带重试的单条分类"""
        for attempt in range(retries + 1):
            try:
                return self.classify_fn(text, labels)
            except Exception as e:
                if attempt < retries:
                    time.sleep(1 * (attempt + 1))  # 指数退避
                else:
                    raise
    
    def classify_dataframe(self, df: pd.DataFrame, text_column: str,
                            labels: List[str], 
                            result_column: str = "category",
                            save_path: Optional[str] = None) -> pd.DataFrame:
        """对 DataFrame 进行批量分类，可选断点续传"""
        # 断点续传：检查已有结果
        if save_path and os.path.exists(save_path):
            saved_df = pd.read_csv(save_path)
            processed = len(saved_df)
            if processed > 0:
                print(f"检测到已有 {processed} 条已处理结果，继续处理剩余...")
                df = df.iloc[processed:]
        
        texts = df[text_column].tolist()
        results = self.classify_batch(texts, labels)
        
        df[result_column] = [r.get("category", str(r)) if not r.get("error") 
                             else "ERROR" for r in results]
        
        # 如果指定了保存路径，每批后自动保存
        if save_path:
            if os.path.exists(save_path):
                existing = pd.read_csv(save_path)
                df = pd.concat([existing, df], ignore_index=True)
            df.to_csv(save_path, index=False)
            print(f"结果已保存至 {save_path}")
        
        return df


# === Block 7 (python) ===
import hashlib
import sqlite3
import json
import os
from typing import Optional, List, Dict

class ClassificationCache:
    """基于 SQLite 的分类结果缓存，支持 TTL 过期"""
    
    def __init__(self, db_path: str = "classify_cache.db", ttl_days: int = 7):
        self.db_path = db_path
        self.ttl_days = ttl_days
        self.conn = sqlite3.connect(db_path)
        self._init_db()
    
    def _init_db(self):
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS cache (
                text_hash TEXT,
                labels_hash TEXT,
                result TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (text_hash, labels_hash)
            )
        """)
        # 清理过期缓存
        self.conn.execute("""
            DELETE FROM cache 
            WHERE created_at < datetime('now', ?)
        """, (f'-{self.ttl_days} days',))
        self.conn.commit()
    
    def _hash(self, text: str) -> str:
        return hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]
    
    def _labels_hash(self, labels: List[str]) -> str:
        return hashlib.sha256(
            json.dumps(labels, ensure_ascii=False, sort_keys=True).encode()
        ).hexdigest()[:16]
    
    def get(self, text: str, labels: List[str]) -> Optional[Dict]:
        h = self._hash(text)
        lh = self._labels_hash(labels)
        cursor = self.conn.execute(
            "SELECT result FROM cache WHERE text_hash = ? AND labels_hash = ?",
            (h, lh)
        )
        row = cursor.fetchone()
        return json.loads(row[0]) if row else None
    
    def set(self, text: str, labels: List[str], result: Dict):
        h = self._hash(text)
        lh = self._labels_hash(labels)
        self.conn.execute(
            "INSERT OR REPLACE INTO cache (text_hash, labels_hash, result) VALUES (?, ?, ?)",
            (h, lh, json.dumps(result, ensure_ascii=False))
        )
        self.conn.commit()
    
    def stats(self) -> Dict:
        cursor = self.conn.execute(
            "SELECT COUNT(*), MIN(created_at), MAX(created_at) FROM cache"
        )
        count, min_ts, max_ts = cursor.fetchone()
        return {
            "total_entries": count,
            "oldest": min_ts,
            "newest": max_ts,
            "db_file_size": os.path.getsize(self.db_path)
        }


# === Block 8 (python) ===
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    classification_report, confusion_matrix
)
import seaborn as sns
import matplotlib.pyplot as plt

class ClassificationEvaluator:
    """分类评估器，支持可视化"""
    
    def __init__(self):
        self.y_true = []
        self.y_pred = []
    
    def add_result(self, true_label: str, pred_label: str):
        self.y_true.append(true_label)
        self.y_pred.append(pred_label)
    
    def add_batch(self, true_labels: List[str], pred_labels: List[str]):
        self.y_true.extend(true_labels)
        self.y_pred.extend(pred_labels)
    
    def evaluate(self) -> Dict:
        """计算全面评估指标"""
        accuracy = accuracy_score(self.y_true, self.y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(
            self.y_true, self.y_pred, average="weighted"
        )
        
        # 各类别指标
        per_class = classification_report(
            self.y_true, self.y_pred, output_dict=True
        )
        
        # 混淆矩阵
        cm = confusion_matrix(self.y_true, self.y_pred)
        
        return {
            "accuracy": accuracy,
            "precision_weighted": precision,
            "recall_weighted": recall,
            "f1_weighted": f1,
            "per_class": per_class,
            "confusion_matrix": cm.tolist(),
            "total_samples": len(self.y_true)
        }
    
    def plot_confusion_matrix(self, labels: List[str], 
                               figsize: Tuple[int, int] = (10, 8)):
        """绘制混淆矩阵热力图"""
        cm = confusion_matrix(self.y_true, self.y_pred)
        plt.figure(figsize=figsize)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=labels, yticklabels=labels)
        plt.title('混淆矩阵 - Confusion Matrix')
        plt.xlabel('预测类别')
        plt.ylabel('真实类别')
        plt.tight_layout()
        plt.show()


# === Block 9 (python) ===
# 构建完整的商品评论情感分析系统
labels = ["正面评价", "负面评价", "中性评价"]

# 准备 Few-Shot 示例
training_data = [
    ("质量非常好，做工精细，性价比很高", "正面评价"),
    ("发货太慢了，等了一个星期都没到", "负面评价"),
    ("一般般吧，凑合用没问题", "中性评价"),
    ("包装精美，客服态度也很好", "正面评价"),
    ("用了三天就坏了，质量堪忧", "负面评价"),
    ("价格还算合理，但功能一般", "中性评价")
]

# 用聚类采样自动选取最优示例
texts = [t[0] for t in training_data]
cats = [t[1] for t in training_data]
optimal_indices = cluster_sample(texts, cats, n_per_class=2)

# 初始化分类器
classifier = FewShotClassifier(client)
for idx in optimal_indices:
    classifier.add_examples([texts[idx]], [cats[idx]])

# 测试
reviews = [
    "这个产品太惊艳了，强烈推荐给大家！",
    "用了不到一周就出问题了，非常失望。",
    "价格适中，功能满足日常需求。",
    "物流很快，包装有泡沫保护，好评！",
    "和描述完全不符，退货还让我出运费。"
]

print("商品评论情感分析结果：")
print("-" * 40)
for review in reviews:
    result = classifier.classify(review, labels)
    print(f"📝 {review[:25]}... → {result['category']}")


# === Block 10 (python) ===
# 新闻自动分类系统（包含预处理 + 分类 + 后处理）
import re

def preprocess_news(text: str) -> str:
    """新闻文本预处理"""
    # 去除HTML标签
    text = re.sub(r'<[^>]+>', '', text)
    # 去除多余空白
    text = re.sub(r'\s+', '', text)
    # 截断超长文本（LLM上下文限制）
    return text[:2000]

def postprocess_category(raw_category: str, valid_categories: List[str]) -> str:
    """分类结果后处理"""
    # 模糊匹配
    for cat in valid_categories:
        if cat in raw_category or raw_category in cat:
            return cat
    # 相似度匹配
    from difflib import get_close_matches
    matches = get_close_matches(raw_category, valid_categories, n=1, cutoff=0.6)
    return matches[0] if matches else "其他"

# 完整流程
news_labels = ["科技", "体育", "财经", "教育", "健康", "娱乐"]

def classify_news(text: str, classifier) -> str:
    """新闻分类全流程"""
    cleaned = preprocess_news(text)
    raw_result = classifier.classify(cleaned, news_labels)
    return postprocess_category(raw_result["category"], news_labels)

# 批量处理
news_df = pd.read_csv("news_articles.csv")
engine = BatchClassificationEngine(lambda t, l: classify_news(t, classifier))
news_df = engine.classify_dataframe(news_df, "content", news_labels)
news_df.to_csv("classified_news.csv", index=False)


# === Block 11 (python) ===
class ErrorAnalyzer:
    """分类错误分析器，用于定位系统性问题"""
    
    def __init__(self):
        self.errors = []  # [(text, true_label, pred_label, confidence)]
    
    def record_error(self, text, true_label, pred_label, confidence=0):
        self.errors.append({
            "text": text, "true": true_label, 
            "pred": pred_label, "confidence": confidence
        })
    
    def analyze(self):
        if not self.errors:
            return {"message": "无错误记录"}
        
        total = len(self.errors)
        
        # 混淆分析：哪些类别最容易被混淆
        confusion_pairs = {}
        for e in self.errors:
            key = f"{e['true']}→{e['pred']}"
            confusion_pairs[key] = confusion_pairs.get(key, 0) + 1
        
        top_confusions = sorted(
            confusion_pairs.items(), key=lambda x: x[1], reverse=True
        )[:5]
        
        # 置信度分析：错误样本的置信度分布
        low_conf_errors = [e for e in self.errors if e["confidence"] < 0.5]
        high_conf_errors = [e for e in self.errors if e["confidence"] >= 0.8]
        
        # 类别级错误率
        class_errors = {}
        for e in self.errors:
            c = e["true"]
            if c not in class_errors:
                class_errors[c] = {"total": 0, "errors": 0}
            class_errors[c]["errors"] += 1
        
        return {
            "total_errors": total,
            "top_confusions": top_confusions,
            "low_confidence_errors": len(low_conf_errors),
            "high_confidence_errors": len(high_conf_errors),
            "class_level_errors": class_errors
        }

