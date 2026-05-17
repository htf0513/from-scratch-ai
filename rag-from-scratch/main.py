"""
手写 RAG 检索增强生成系统
From-scratch implementation
"""

# === Block 1 (python) ===
from dataclasses import dataclass, field
from typing import Optional
from datetime import datetime


@dataclass
class Document:
    """统一文档数据结构"""
    content: str                # 文档文本内容
    metadata: dict = field(default_factory=dict)  # 元信息
    
    # 自动填充
    doc_id: Optional[str] = None
    chunk_id: Optional[str] = None
    added_at: str = field(default_factory=lambda: datetime.now().isoformat())


@dataclass
class Chunk(Document):
    """文本分块，继承自 Document"""
    chunk_index: int = 0        # 在原始文档中的分块序号
    embedding: Optional[list[float]] = None  # 向量
    score: float = 0.0           # 检索匹配分数


# === Block 2 (python) ===
import os
import re
from abc import ABC, abstractmethod


class BaseLoader(ABC):
    """文档加载器基类"""
    
    @abstractmethod
    def load(self, source: str) -> list[Document]:
        """加载文档，返回 Document 列表"""
        pass


class TextLoader(BaseLoader):
    """纯文本加载器"""
    
    def load(self, source: str) -> list[Document]:
        with open(source, 'r', encoding='utf-8') as f:
            content = f.read()
        return [Document(
            content=content,
            metadata={"source": source, "type": "text"}
        )]


class MarkdownLoader(BaseLoader):
    """Markdown 文档加载器，保留标题层级信息"""
    
    def load(self, source: str) -> list[Document]:
        with open(source, 'r', encoding='utf-8') as f:
            text = f.read()
        
        # 提取标题作为章节元信息
        titles = re.findall(r'^(#{1,6})\s+(.+)$', text, re.MULTILINE)
        
        return [Document(
            content=text,
            metadata={
                "source": source,
                "type": "markdown",
                "titles": [f"{'#'*n} {t}" for n, t in titles]
            }
        )]


class DirectoryLoader(BaseLoader):
    """目录加载器，递归加载目录下所有文档"""
    
    def __init__(self, glob_pattern: str = "*"):
        self.glob_pattern = glob_pattern
    
    def load(self, source: str) -> list[Document]:
        docs = []
        for root, dirs, files in os.walk(source):
            for fname in files:
                fpath = os.path.join(root, fname)
                ext = os.path.splitext(fname)[1].lower()
                
                if ext == '.txt':
                    loader = TextLoader()
                elif ext in ('.md', '.markdown'):
                    loader = MarkdownLoader()
                else:
                    continue  # 跳过不支持的类型
                
                try:
                    docs.extend(loader.load(fpath))
                except Exception as e:
                    print(f"加载失败 {fpath}: {e}")
        
        return docs


# === Block 3 (python) ===
import re


class TextCleaner:
    """文本清洗器"""
    
    @staticmethod
    def clean(text: str) -> str:
        """基础清洗"""
        # 合并连续空白
        text = re.sub(r'\s+', ' ', text)
        # 移除控制字符 (保留换行和制表符)
        text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', text)
        # 统一引号
        text = text.replace('"', '"').replace('"', '"')
        text = text.replace(''', "'").replace(''', "'")
        return text.strip()
    
    @staticmethod
    def clean_html(html_text: str) -> str:
        """HTML 文本清洗"""
        # 移除 script 和 style 标签
        text = re.sub(r'<(script|style)[^>]*>.*?</\1>', '', html_text, flags=re.DOTALL)
        # 移除 HTML 标签
        text = re.sub(r'<[^>]+>', '', text)
        # 解码 HTML 实体
        text = html_text.replace('&amp;', '&').replace('&lt;', '<')
        text = text.replace('&gt;', '>').replace('&nbsp;', ' ')
        return TextCleaner.clean(text)


# === Block 4 (python) ===
from typing import Callable


class RecursiveCharacterSplitter:
    """
    递归字符分割器
    
    按优先级依次尝试分隔符列表，保证每个分块不超过 chunk_size。
    """
    
    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 64,
        separators: list[str] = None,
        length_fn: Callable[[str], int] = len,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.length_fn = length_fn
        
        # 默认分隔符优先级：段落 > 句子 > 从句 > 标点 > 字符
        self.separators = separators or [
            "\n\n",   # 段落
            "\n",     # 行
            "。",     # 句号（中文）
            ". ",     # 句号（英文）
            "！",     # 感叹号
            "？",     # 问号
            "；",     # 分号
            "，",     # 逗号
            ", ",     # 逗号（英文）
            " ",      # 空格
            "",       # 字符级回退
        ]
    
    def _split_with_separator(self, text: str, separator: str) -> list[str]:
        """使用指定分隔符分割文本"""
        if separator:
            parts = text.split(separator)
            # 对于非空分隔符，将分隔符保留在片段末尾
            result = []
            for i, part in enumerate(parts):
                if i < len(parts) - 1:
                    result.append(part + separator)
                else:
                    result.append(part)
            return [r for r in result if r.strip()]
        else:
            # 字符级回退：按字符切
            return list(text)
    
    def _merge_splits(self, splits: list[str], separator: str) -> list[str]:
        """将碎片合并为不超过 chunk_size 的块"""
        chunks = []
        current = []
        current_len = 0
        
        for split in splits:
            split_len = self.length_fn(split)
            
            if current_len + split_len > self.chunk_size:
                # 当前块已满，保存
                if current:
                    chunks.append(separator.join(current))
                # 从 overlap 开始构建新块
                overlap_text = ""
                if self.chunk_overlap > 0 and chunks:
                    # 从当前块尾部取 overlap 长度的文本
                    merged = separator.join(current)
                    overlap_len = min(self.chunk_overlap, self.length_fn(merged))
                    overlap_text = merged[-overlap_len:] if overlap_len > 0 else ""
                
                current = [overlap_text] if overlap_text else []
                current_len = self.length_fn(overlap_text) if overlap_text else 0
            
            current.append(split)
            current_len += split_len
        
        if current:
            chunks.append(separator.join(current))
        
        return [c for c in chunks if c.strip()]
    
    def split_text(self, text: str) -> list[str]:
        """递归分割文本"""
        return self._split(text, self.separators)
    
    def _split(self, text: str, separators: list[str]) -> list[str]:
        """递归分割核心逻辑"""
        final_chunks = []
        separator = separators[0]
        rest_separators = separators[1:]
        
        splits = self._split_with_separator(text, separator)
        
        # 合并碎片
        merged = self._merge_splits(splits, separator)
        
        for chunk in merged:
            if self.length_fn(chunk) > self.chunk_size and rest_separators:
                # 块仍然太大，递归用更细的分隔符
                sub_chunks = self._split(chunk, rest_separators)
                final_chunks.extend(sub_chunks)
            else:
                final_chunks.append(chunk)
        
        return final_chunks
    
    def split_documents(self, documents: list[Document]) -> list[Chunk]:
        """将 Document 列表分割为 Chunk 列表"""
        chunks = []
        
        for doc in documents:
            text_chunks = self.split_text(doc.content)
            for i, text in enumerate(text_chunks):
                chunks.append(Chunk(
                    content=text,
                    metadata={**doc.metadata},
                    doc_id=doc.doc_id or f"doc_{hash(doc.content) & 0xFFFFFFFF}",
                    chunk_index=i,
                ))
        
        return chunks


# === Block 5 (python) ===
import numpy as np
from typing import Protocol


class EmbeddingModel(Protocol):
    """嵌入模型接口"""
    
    def encode(self, texts: list[str]) -> list[list[float]]:
        """将文本列表编码为向量列表"""
        ...
    
    @property
    def dimension(self) -> int:
        """向量维度"""
        ...


class BgeEmbedding:
    """
    BGE (BAAI General Embedding) 模型封装
    
    使用 sentence-transformers 加载 BGE 系列模型。
    安装：pip install sentence-transformers
    """
    
    def __init__(self, model_name: str = "BAAI/bge-base-zh-v1.5"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)
        self._dimension = self.model.get_sentence_embedding_dimension()
    
    def encode(self, texts: list[str], normalize: bool = True) -> list[list[float]]:
        # BGE 模型要求添加 query prefix 来区分查询和文档
        embeddings = self.model.encode(
            texts,
            normalize_embeddings=normalize,
            show_progress_bar=False,
        )
        return embeddings.tolist()
    
    @property
    def dimension(self) -> int:
        return self._dimension


class SimpleLocalEmbedding:
    """
    轻量本地嵌入模型——用词袋+TF-IDF 模拟
    
    仅用于演示和测试，生产环境请使用 BGE/OpenAI/text2vec 等模型
    """
    
    def __init__(self, vocab_size: int = 5000):
        self.vocab = {}
        self.vocab_size = vocab_size
        self._dim = vocab_size
    
    def _tokenize(self, text: str) -> list[str]:
        """简单分词"""
        # 中文按字+英文按词
        tokens = []
        eng_word = ""
        for char in text.lower():
            if '\u4e00' <= char <= '\u9fff' or char in '，。！？；：、':
                if eng_word:
                    tokens.append(eng_word)
                    eng_word = ""
                if '\u4e00' <= char <= '\u9fff':
                    tokens.append(char)
            elif char.isalnum() or char == '_':
                eng_word += char
            else:
                if eng_word:
                    tokens.append(eng_word)
                    eng_word = ""
        if eng_word:
            tokens.append(eng_word)
        return tokens
    
    def encode(self, texts: list[str]) -> list[list[float]]:
        # 构建词频向量（简化版 TF）
        result = []
        for text in texts:
            tokens = self._tokenize(text)
            vec = np.zeros(self._dim)
            for tok in tokens:
                idx = hash(tok) % self._dim
                vec[idx] += 1
            # L2 归一化
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            result.append(vec.tolist())
        return result
    
    @property
    def dimension(self) -> int:
        return self._dim


# === Block 6 (python) ===
import hashlib
import json
import os
from functools import lru_cache


class EmbeddingCache:
    """嵌入结果缓存（磁盘持久化）"""
    
    def __init__(self, cache_dir: str = "./embedding_cache"):
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
    
    def _hash(self, text: str, model_name: str) -> str:
        key = f"{model_name}:{text}"
        return hashlib.md5(key.encode()).hexdigest()
    
    def get(self, text: str, model_name: str) -> list[float] | None:
        path = os.path.join(self.cache_dir, self._hash(text, model_name) + ".json")
        if os.path.exists(path):
            with open(path) as f:
                return json.load(f)
        return None
    
    def set(self, text: str, model_name: str, embedding: list[float]):
        path = os.path.join(self.cache_dir, self._hash(text, model_name) + ".json")
        with open(path, 'w') as f:
            json.dump(embedding, f)


def batch_encode(
    model: EmbeddingModel,
    texts: list[str],
    batch_size: int = 32,
    cache: EmbeddingCache | None = None,
    model_name: str = "default",
) -> list[list[float]]:
    """批量编码，支持缓存"""
    results = [None] * len(texts)
    uncached_indices = []
    uncached_texts = []
    
    if cache:
        for i, text in enumerate(texts):
            cached = cache.get(text, model_name)
            if cached is not None:
                results[i] = cached
            else:
                uncached_indices.append(i)
                uncached_texts.append(text)
    else:
        uncached_indices = list(range(len(texts)))
        uncached_texts = texts
    
    # 分批次编码
    for start in range(0, len(uncached_texts), batch_size):
        batch = uncached_texts[start:start + batch_size]
        batch_embeddings = model.encode(batch)
        
        for j, emb in enumerate(batch_embeddings):
            idx = uncached_indices[start + j]
            results[idx] = emb
            if cache:
                cache.set(uncached_texts[start + j], model_name, emb)
    
    return results


# === Block 7 (python) ===
import numpy as np


class VectorStore:
    """
    向量存储与检索
    
    底层使用 FAISS IndexFlatIP（内积/余弦相似度）
    安装：pip install faiss-cpu
    """
    
    def __init__(self, dimension: int, metric: str = "cosine"):
        import faiss
        
        self.dimension = dimension
        self.metric = metric
        
        if metric == "cosine":
            # 内积 + L2归一化 = 余弦相似度
            self.index = faiss.IndexFlatIP(dimension)
        elif metric == "l2":
            self.index = faiss.IndexFlatL2(dimension)
        else:
            raise ValueError(f"不支持的度量: {metric}")
        
        self.chunks: list[Chunk] = []  # 索引映射
    
    def add_chunks(self, chunks: list[Chunk]):
        """添加 Chunk 及其向量到索引"""
        if not chunks:
            return
        
        # 提取向量
        vectors = []
        valid_chunks = []
        for chunk in chunks:
            if chunk.embedding is not None and len(chunk.embedding) == self.dimension:
                vectors.append(chunk.embedding)
                valid_chunks.append(chunk)
        
        if not vectors:
            return
        
        # FAISS 需要 float32 numpy 数组
        matrix = np.array(vectors, dtype=np.float32)
        
        if self.metric == "cosine":
            # 余弦相似度：需要 L2 归一化
            faiss.normalize_L2(matrix)
        
        self.index.add(matrix)
        self.chunks.extend(valid_chunks)
    
    def search(
        self,
        query_vector: list[float],
        top_k: int = 10,
    ) -> list[tuple[Chunk, float]]:
        """
        检索最相似的 top_k 个 Chunk
        
        返回: [(Chunk, score)]
        """
        # 查询向量预处理
        query = np.array([query_vector], dtype=np.float32)
        if self.metric == "cosine":
            import faiss
            faiss.normalize_L2(query)
        
        scores, indices = self.index.search(query, min(top_k, len(self.chunks)))
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0 and idx < len(self.chunks):
                chunk = self.chunks[idx]
                chunk.score = float(score)
                results.append((chunk, float(score)))
        
        return results
    
    @property
    def total_chunks(self) -> int:
        return len(self.chunks)
    
    def save(self, path: str):
        """保存索引到磁盘"""
        import faiss
        faiss.write_index(self.index, path + ".faiss")
        
        # 保存 Chunk 元数据
        import pickle
        with open(path + ".pkl", 'wb') as f:
            pickle.dump(self.chunks, f)
    
    def load(self, path: str):
        """从磁盘加载索引"""
        import faiss
        self.index = faiss.read_index(path + ".faiss")
        
        import pickle
        with open(path + ".pkl", 'rb') as f:
            self.chunks = pickle.load(f)


# === Block 8 (python) ===
import math
from collections import Counter


class BM25Retriever:
    """
    BM25 检索器（关键词匹配）
    
    在向量检索的基础上补充精确的关键词匹配能力。
    """
    
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.chunks: list[Chunk] = []
        self.avg_doc_len: float = 0
        self.doc_freq: dict[str, int] = {}
        self.total_docs: int = 0
    
    def fit(self, chunks: list[Chunk]):
        """在 Chunk 集合上构建 BM25 索引"""
        self.chunks = chunks
        self.total_docs = len(chunks)
        
        # 统计文档频率
        doc_term_sets = []
        total_len = 0
        for chunk in chunks:
            terms = set(self._tokenize(chunk.content))
            doc_term_sets.append(terms)
            total_len += len(self._tokenize(chunk.content))
        
        self.avg_doc_len = total_len / max(self.total_docs, 1)
        
        # 计算 DF（包含该词的文档数）
        all_terms = [t for terms in doc_term_sets for t in terms]
        self.doc_freq = dict(Counter(all_terms))
    
    def _tokenize(self, text: str) -> list[str]:
        """简单的分词（中文按字+英文按词）"""
        tokens = []
        word = ""
        for char in text.lower():
            if '\u4e00' <= char <= '\u9fff':
                if word:
                    tokens.append(word)
                    word = ""
                tokens.append(char)
            elif char.isalnum():
                word += char
            else:
                if word:
                    tokens.append(word)
                    word = ""
        if word:
            tokens.append(word)
        return tokens
    
    def search(self, query: str, top_k: int = 10) -> list[tuple[Chunk, float]]:
        """BM25 检索"""
        query_terms = self._tokenize(query)
        if not query_terms:
            return []
        
        scores = []
        for chunk in self.chunks:
            doc_terms = self._tokenize(chunk.content)
            doc_len = len(doc_terms)
            term_counts = Counter(doc_terms)
            
            score = 0.0
            for term in query_terms:
                if term not in self.doc_freq:
                    continue
                
                tf = term_counts.get(term, 0)
                df = self.doc_freq[term]
                idf = math.log((self.total_docs - df + 0.5) / (df + 0.5) + 1)
                
                numerator = tf * (self.k1 + 1)
                denominator = tf + self.k1 * (1 - self.b + self.b * doc_len / self.avg_doc_len)
                score += idf * numerator / denominator
            
            scores.append((chunk, score))
        
        # 排序取 top_k
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]


class HybridRetriever:
    """
    混合检索器：向量检索 × BM25 加权融合
    
    通过 RRF (Reciprocal Rank Fusion) 算法融合两种检索结果。
    """
    
    def __init__(
        self,
        vector_store: VectorStore,
        bm25_retriever: BM25Retriever,
        vector_weight: float = 0.5,
        bm25_weight: float = 0.5,
        rrf_k: int = 60,  # RRF 常数
    ):
        self.vector_store = vector_store
        self.bm25_retriever = bm25_retriever
        self.vector_weight = vector_weight
        self.bm25_weight = bm25_weight
        self.rrf_k = rrf_k
    
    def search(
        self,
        query_text: str,
        query_vector: list[float],
        top_k: int = 10,
    ) -> list[tuple[Chunk, float]]:
        """混合检索"""
        # 向量检索
        vec_results = self.vector_store.search(query_vector, top_k=top_k * 2)
        
        # BM25 检索
        bm25_results = self.bm25_retriever.search(query_text, top_k=top_k * 2)
        
        # RRF 融合
        rank_scores: dict[str, float] = {}
        chunk_map: dict[str, Chunk] = {}
        
        for rank, (chunk, score) in enumerate(vec_results):
            cid = f"{chunk.doc_id}_{chunk.chunk_index}"
            rank_scores[cid] = rank_scores.get(cid, 0) + self.vector_weight / (self.rrf_k + rank + 1)
            chunk_map[cid] = chunk
        
        for rank, (chunk, score) in enumerate(bm25_results):
            cid = f"{chunk.doc_id}_{chunk.chunk_index}"
            rank_scores[cid] = rank_scores.get(cid, 0) + self.bm25_weight / (self.rrf_k + rank + 1)
            chunk_map[cid] = chunk
        
        # 按融合分数排序
        sorted_results = sorted(rank_scores.items(), key=lambda x: x[1], reverse=True)
        
        results = []
        for cid, score in sorted_results[:top_k]:
            chunk = chunk_map[cid]
            chunk.score = score
            results.append((chunk, score))
        
        return results


# === Block 9 (python) ===
class Reranker:
    """
    重排序器：用 Cross-encoder 模型对检索结果重新打分
    
    Cross-encoder 比 Bi-encoder（向量检索）更准确，
    因为它让查询和文档在 Transformer 中做 full attention。
    """
    
    def __init__(self, model_name: str = "BAAI/bge-reranker-base"):
        # 生产环境使用 BGE-reranker 或 Cohere rerank
        # 安装: pip install CrossEncoder
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(model_name)
    
    def rerank(
        self,
        query: str,
        chunks: list[Chunk],
        top_k: int = 5,
    ) -> list[tuple[Chunk, float]]:
        """
        对检索结果重排序
        
        Args:
            query: 原始查询
            chunks: 待排序的 Chunk 列表
            top_k: 保留前 k 个结果
        Returns:
            按相关性降序排列的 (Chunk, score) 列表
        """
        if not chunks:
            return []
        
        # Cross-encoder 需要 (query, document) 对
        pairs = [(query, chunk.content) for chunk in chunks]
        scores = self.model.predict(pairs)
        
        # 排序
        scored = list(zip(chunks, scores.tolist()))
        scored.sort(key=lambda x: x[1], reverse=True)
        
        return scored[:top_k]


class SimpleReranker:
    """
    轻量重排序器——基于关键词重叠率
    
    不依赖外部模型，仅用于演示。
    """
    
    def rerank(
        self,
        query: str,
        chunks: list[Chunk],
        top_k: int = 5,
    ) -> list[tuple[Chunk, float]]:
        query_terms = set(self._tokenize(query))
        
        scored = []
        for chunk in chunks:
            chunk_terms = set(self._tokenize(chunk.content))
            if not query_terms:
                overlap = 0
            else:
                overlap = len(query_terms & chunk_terms) / len(query_terms)
            scored.append((chunk, overlap))
        
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]
    
    def _tokenize(self, text: str) -> list[str]:
        """简单分词（与 BM25 保持一致）"""
        tokens = []
        word = ""
        for char in text.lower():
            if '\u4e00' <= char <= '\u9fff':
                if word:
                    tokens.append(word)
                    word = ""
                tokens.append(char)
            elif char.isalnum():
                word += char
            else:
                if word:
                    tokens.append(word)
                    word = ""
        if word:
            tokens.append(word)
        return tokens


# === Block 10 (python) ===
from typing import Protocol


class LLM(Protocol):
    """LLM 生成接口"""
    
    def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> str:
        ...
    
    @property
    def model_name(self) -> str:
        ...


class DeepSeekLLM:
    """DeepSeek API 封装"""
    
    def __init__(self, api_key: str, model: str = "deepseek-chat"):
        self.api_key = api_key
        self.model_name = model
        self.base_url = "https://api.deepseek.com/v1"
    
    def generate(
        self,
        prompt: str,
        system_prompt: str = "你是一个专业的技术助手，用中文回答用户问题。",
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> str:
        import httpx
        
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        resp = httpx.post(
            f"{self.base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model_name,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            },
            timeout=60,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]


class MockLLM:
    """模拟 LLM（用于测试，不消耗 API 额度）"""
    
    def generate(self, prompt, system_prompt="", temperature=0.7, max_tokens=2048):
        # 截取上下文部分返回
        import re
        match = re.search(r'上下文信息：(.*?)(?:\n\n|\Z)', prompt, re.DOTALL)
        context = match.group(1).strip() if match else ""
        return f"[Mock回答] 基于以下上下文生成答案：\n\n{context[:200]}..."
    
    @property
    def model_name(self):
        return "mock-llm"


# === Block 11 (python) ===
class RAGPromptTemplate:
    """RAG 提示模板"""
    
    DEFAULT_SYSTEM = """你是一个基于知识库的问答助手，请根据提供的上下文信息回答问题。

核心原则：
1. 如果上下文包含答案，请用中文清晰、准确地回答
2. 如果上下文不包含答案，请如实说"根据提供的资料无法回答这个问题"
3. 不要编造信息，不要引用上下文中不存在的内容
4. 如果答案需要分点说明，请使用列表格式
5. 引用原文时在末尾标注来源"""

    DEFAULT_TEMPLATE = """请基于以下上下文信息回答问题。

===== 上下文信息 =====
{context}

===== 问题 =====
{question}

请根据以上上下文回答问题。如果上下文不足以回答，请明确说明。"""

    @classmethod
    def build_prompt(
        cls,
        question: str,
        contexts: list[str],
        sources: list[str] | None = None,
    ) -> str:
        """构建 RAG 生成 Prompt"""
        context_parts = []
        for i, ctx in enumerate(contexts):
            source_info = f"[来源 {i+1}]" if not sources or i >= len(sources) else f"[来源: {sources[i]}]"
            context_parts.append(f"--- 文档片段 {i+1} {source_info} ---\n{ctx}")
        
        context_str = "\n\n".join(context_parts)
        
        return cls.DEFAULT_TEMPLATE.format(
            context=context_str,
            question=question,
        )


# === Block 12 (python) ===
from collections import deque


class ConversationMemory:
    """
    对话记忆管理
    
    支持三种记忆模式：
    1. sliding_window: 滑动窗口（保留最近 N 轮）
    2. summary: 摘要压缩（定期摘要历史）
    3. token_window: 按 token 数裁剪
    """
    
    def __init__(self, mode: str = "sliding_window", max_rounds: int = 5):
        self.mode = mode
        self.max_rounds = max_rounds
        self.history: list[dict] = []
        self.summary: str = ""
    
    def add_turn(self, question: str, answer: str, contexts: list[str] = None):
        """添加一轮对话"""
        self.history.append({
            "question": question,
            "answer": answer,
            "contexts": contexts or [],
        })
        
        if self.mode == "sliding_window" and len(self.history) > self.max_rounds:
            self.history = self.history[-self.max_rounds:]
    
    def get_history_context(self) -> str:
        """获取历史上下文文本"""
        if not self.history:
            return ""
        
        parts = []
        if self.summary:
            parts.append(f"[历史对话摘要]\n{self.summary}\n")
        
        for i, turn in enumerate(self.history):
            parts.append(f"[第 {i+1} 轮]\n用户: {turn['question']}\n助手: {turn['answer']}")
        
        return "\n\n".join(parts)
    
    def generate_summary(self, llm: LLM):
        """用 LLM 生成历史摘要（summary 模式）"""
        if len(self.history) < self.max_rounds:
            return
        
        history_text = self.get_history_context()
        prompt = f"请总结以下对话的核心主题和关键信息：\n\n{history_text}"
        self.summary = llm.generate(prompt, max_tokens=512)
        self.history = []  # 清空原始历史，只保留摘要
    
    def clear(self):
        self.history = []
        self.summary = ""


# === Block 13 (python) ===
class RAGPipeline:
    """
    完整 RAG 流水线
    
    使用方式：


# === Block 14 (python) ===
# 初始化组件
embedder = BgeEmbedding("BAAI/bge-base-zh-v1.5")
llm = DeepSeekLLM(api_key="your-api-key-here")
splitter = RecursiveCharacterSplitter(chunk_size=512, chunk_overlap=64)
vector_store = VectorStore(dimension=embedder.dimension)
reranker = Reranker("BAAI/bge-reranker-base")

# 组装 RAG 系统
rag = RAGPipeline(
    embedding_model=embedder,
    llm=llm,
    splitter=splitter,
    vector_store=vector_store,
    reranker=reranker,
    top_k_retrieve=15,
    top_k_rerank=5,
)

# 加载文档
loader = MarkdownLoader()
docs = loader.load("my_knowledge_base.md")
rag.index_documents(docs)

# 问答
answer = rag.query("什么是检索增强生成？")
print(answer)


# === Block 15 (python) ===
class RAGEvaluator:
    """简易 RAG 评估器"""
    
    def __init__(self, rag_pipeline: RAGPipeline):
        self.rag = rag_pipeline
    
    def evaluate_retrieval(
        self,
        test_cases: list[dict],
        k_values: list[int] = [3, 5, 10],
    ) -> dict:
        """
        test_cases: [{"question": "...", "relevant_chunks": ["..."]}]
        """
        results = {k: {"hit_rate": 0, "mrr": 0.0} for k in k_values}
        
        for case in test_cases:
            retrieved = self.rag.retrieve(case["question"])
            retrieved_texts = [c.content[:100] for c in retrieved]  # 取前100字比较
            
            for k in k_values:
                top_k = retrieved_texts[:k]
                hits = sum(
                    1 for rel in case["relevant_chunks"]
                    if any(rel[:50] in t for t in top_k)
                )
                if hits > 0:
                    results[k]["hit_rate"] += 1
                    
                    # MRR: 第一个相关结果的位置
                    first_rel_rank = None
                    for rank, t in enumerate(top_k):
                        if any(rel[:50] in t for rel in case["relevant_chunks"]):
                            first_rel_rank = rank + 1
                            break
                    if first_rel_rank:
                        results[k]["mrr"] += 1.0 / first_rel_rank
        
        n = len(test_cases)
        for k in k_values:
            results[k]["hit_rate"] /= n
            results[k]["mrr"] /= n
        
        return results


# === Block 16 (python) ===
class AgenticRAG:
    """
    Agentic RAG：RAG + 工具调用
    
    让 LLM 自主决定：
    - 何时需要检索
    - 用什么关键词检索
    - 是否需要多次检索
    - 何时直接回答
    """
    
    def __init__(self, rag: RAGPipeline, llm: LLM):
        self.rag = rag
        self.llm = llm
    
    def query(self, question: str, max_retrievals: int = 3) -> str:
        thoughts = []
        context_so_far = []
        
        for i in range(max_retrievals):
            # 让 LLM 决定搜索策略
            strategy_prompt = f"""你是一个 RAG 策略规划器。
问题: {question}

{'已经检索到的信息:' + str(context_so_far) if context_so_far else '尚未检索。'}

请决定下一步:
1. SEARCH: 需要搜索更多信息，请给出搜索关键词
2. ANSWER: 已有足够信息，可以回答

输出格式: {{"action": "SEARCH"|"ANSWER", "query": "搜索关键词"}}
"""
            decision = self.llm.generate(strategy_prompt, max_tokens=256)
            
            import json
            try:
                decision = json.loads(decision)
            except:
                decision = {"action": "ANSWER"}
            
            if decision["action"] == "SEARCH":
                search_query = decision.get("query", question)
                retrieved = self.rag.retrieve(search_query)
                context_so_far.extend([c.content for c in retrieved])
                thoughts.append(f"第{i+1}次检索: {search_query} → 获取{len(retrieved)}个片段")
            else:
                break
        
        # 用所有收集到的上下文生成最终答案
        prompt = RAGPromptTemplate.build_prompt(question, context_so_far)
        return self.llm.generate(prompt)


# === Block 17 (python) ===
class GraphRAG:
    """
    Graph RAG：用图结构组织知识
    
    实体关系 → Neo4j/NetworkX 图数据库
    检索时先找相关实体，再沿关系扩散获取上下文
    """
    
    def __init__(self, llm: LLM):
        self.llm = llm
        self.graph = {}  # {entity: {relation: [related_entities]}}
    
    def add_triple(self, head: str, relation: str, tail: str):
        """添加知识三元组"""
        if head not in self.graph:
            self.graph[head] = {}
        if relation not in self.graph[head]:
            self.graph[head][relation] = []
        self.graph[head][relation].append(tail)
    
    def query(self, question: str, max_depth: int = 2):
        """图检索 + 生成"""
        # 1. 提取问题中的实体
        extract_prompt = f"从以下问题中提取关键实体（人名、概念、技术术语等）：{question}"
        entities_text = self.llm.generate(extract_prompt, max_tokens=128)
        
        # 2. 从图中搜索相关实体并扩散
        context_parts = []
        for entity in self.graph:
            if any(e in entity for e in entities_text.split()):
                context_parts.append(self._explore(entity, depth=max_depth))
        
        # 3. 生成答案
        context = "\n".join(context_parts)
        prompt = RAGPromptTemplate.build_prompt(question, [context])
        return self.llm.generate(prompt)
    
    def _explore(self, entity: str, depth: int) -> str:
        """广度优先探索实体关系"""
        if depth <= 0 or entity not in self.graph:
            return entity
        
        related = []
        for relation, targets in self.graph[entity].items():
            for target in targets:
                sub = self._explore(target, depth - 1)
                related.append(f"{entity} --[{relation}]--> {sub}")
        
        return "\n".join(related)


# === Block 18 (python) ===
class RAGCache:
    """RAG 结果缓存（LRU + TTL）"""
    
    def __init__(self, capacity: int = 1000, ttl_seconds: int = 3600):
        self.cache = {}
        self.ttl = {}
        self.capacity = capacity
        self.ttl_seconds = ttl_seconds
    
    def get(self, question: str) -> str | None:
        if question in self.cache:
            if time.time() - self.ttl[question] < self.ttl_seconds:
                return self.cache[question]
            else:
                del self.cache[question]
                del self.ttl[question]
        return None
    
    def set(self, question: str, answer: str):
        if len(self.cache) >= self.capacity:
            # LRU: 淘汰最早的
            oldest = min(self.ttl, key=self.ttl.get)
            del self.cache[oldest]
            del self.ttl[oldest]
        self.cache[question] = answer
        self.ttl[question] = time.time()

