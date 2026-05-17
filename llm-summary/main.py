"""
手写 AI 内容摘要系统
From-scratch implementation
"""

# === Block 1 (python) ===
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
import re
import json
from abc import ABC, abstractmethod


@dataclass
class Chunk:
    """文本分块，保证语义完整性"""
    id: int
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    # 元数据包括：起始位置、标题层级、所属章节等


@dataclass
class KeyPoint:
    """关键信息点"""
    text: str
    category: str  # 'opinion' | 'data' | 'entity' | 'action'
    confidence: float = 1.0


@dataclass
class SummaryResult:
    """摘要结果"""
    short_summary: str          # 一句话摘要
    detailed_summary: str       # 详细摘要
    key_points: List[KeyPoint]  # 关键信息
    chunks_count: int = 0       # 处理的文本块数
    tokens_consumed: int = 0    # Token 消耗
    strategy: str = "hierarchical"  # 使用的策略


# === Block 2 (python) ===
class SmartTextChunker:
    """智能文本分块器，按语义边界分割"""

    def __init__(self, max_chunk_size: int = 2000):
        self.max_chunk_size = max_chunk_size

    def chunk(self, text: str) -> List[Chunk]:
        """按优先级分割：标题 > 段落 > 句子"""
        chunks = []
        segments = self._split_by_headings(text)

        for i, seg in enumerate(segments):
            if len(seg["text"]) <= self.max_chunk_size:
                chunks.append(Chunk(
                    id=len(chunks),
                    text=seg["text"],
                    metadata={"section": seg["section"], "level": seg["level"]}
                ))
            else:
                # 超长片段按段落分割
                sub_chunks = self._split_by_paragraphs(seg)
                chunks.extend(sub_chunks)

        return chunks

    def _split_by_headings(self, text: str) -> List[Dict]:
        """按标题分割（## 或 ### 或 --- 分割线）"""
        # 匹配 Markdown 标题
        heading_pattern = r'(?:^|\n)(#{1,3})\s+(.+?)(?:\n|$)'
        segments = []
        last_end = 0

        for match in re.finditer(heading_pattern, text):
            start = match.start()
            if start > last_end:
                prev_text = text[last_end:start].strip()
                if prev_text:
                    segments.append({
                        "text": prev_text,
                        "section": "前言/其他",
                        "level": 0
                    })
            section_title = match.group(2).strip()
            level = len(match.group(1))
            last_end = start
            # 查找该标题的段落范围
            next_heading = re.search(r'(?:^|\n)#{1,3}\s+', text[match.end():])
            if next_heading:
                section_text = text[match.end():match.end() + next_heading.start()].strip()
            else:
                section_text = text[match.end():].strip()

            segments.append({
                "text": f"## {section_title}\n\n{section_text}",
                "section": section_title,
                "level": level
            })
            last_end = match.end() + (next_heading.start() if next_heading else len(text))

        # 处理剩余文本（标题前的部分）
        if not segments:
            segments = [{"text": text, "section": "", "level": 0}]

        return segments

    def _split_by_paragraphs(self, seg: Dict) -> List[Chunk]:
        """大段落拆分为多个语义块"""
        paragraphs = seg["text"].split("\n\n")
        chunks = []
        buffer = []
        buffer_len = 0

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            if buffer_len + len(para) > self.max_chunk_size and buffer:
                chunks.append(Chunk(
                    id=len(chunks),
                    text="\n\n".join(buffer),
                    metadata={"section": seg["section"], "level": seg["level"]}
                ))
                buffer = [para]
                buffer_len = len(para)
            else:
                buffer.append(para)
                buffer_len += len(para)

        if buffer:
            chunks.append(Chunk(
                id=len(chunks),
                text="\n\n".join(buffer),
                metadata={"section": seg["section"], "level": seg["level"]}
            ))

        return chunks


# === Block 3 (python) ===
text = """
# 标题一

第一段内容。包含一些描述性文字。

第二段内容。继续描述。

## 子标题-1

子标题下的详细内容，超过2000字的话会被进一步拆分。

## 子标题-2

另一个子标题的内容。
"""

chunker = SmartTextChunker(max_chunk_size=2000)
chunks = chunker.chunk(text)
for c in chunks:
    print(f"[{c.id}] section={c.metadata['section']} | len={len(c.text)}")


# === Block 4 (python) ===
import requests
from typing import Optional


class LLMClient:
    """轻量级 LLM API 客户端封装"""

    def __init__(self, provider: str = "openai",
                 api_key: str = "",
                 base_url: str = "",
                 model: str = "gpt-4o-mini"):
        self.provider = provider
        self.api_key = api_key
        self.model = model

        if not base_url:
            if provider == "openai":
                base_url = "https://api.openai.com/v1"
            elif provider == "deepseek":
                base_url = "https://api.deepseek.com/v1"
            elif provider == "siliconflow":
                base_url = "https://api.siliconflow.cn/v1"
        self.base_url = base_url

    def chat(self, messages: List[Dict], max_tokens: int = 1024,
             temperature: float = 0.3) -> str:
        """调用 LLM 聊天接口"""
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature
        }

        resp = requests.post(
            f"{self.base_url}/chat/completions",
            headers=headers,
            json=payload,
            timeout=60
        )
        resp.raise_for_status()
        data = resp.json()

        return data["choices"][0]["message"]["content"]

    def count_tokens(self, text: str) -> int:
        """粗略估算 token 数（中文约 1.5 tokens/字）"""
        char_count = len(text)
        # 粗略估计：英文 4 chars/token，中文 1.5 chars/token
        chinese_chars = len(re.findall(r'[\u4e00-\u9fff]', text))
        english_chars = char_count - chinese_chars
        return int(chinese_chars * 1.5 + english_chars / 4)


# === Block 5 (python) ===
class SummaryPrompts:
    """摘要提示词模板中心"""

    @staticmethod
    def chunk_summary_prompt(chunk: Chunk, ratio: str = "medium") -> str:
        """单块摘要提示词"""
        ratio_guide = {
            "short": "用 2-3 句话概括核心内容",
            "medium": "用 1 个段落（100-200字）完整概括",
            "detailed": "用 2-3 个段落详细概括，保留关键论据和数据"
        }

        return f"""你是一个专业的内容摘要助手。请为以下文本生成摘要。

摘要要求：{ratio_guide.get(ratio, ratio_guide["medium"])}

要求：
1. 忠实于原文，不添加原文没有的信息
2. 保留关键数据、日期、人名等具体信息
3. 保持客观，不加入评价性语言
4. 如果该块有标题，在摘要开头标注"[章节：标题名]"

文本内容：
{chunk.text[:8000]}  # 防止超长
"""

    @staticmethod
    def aggregate_summary_prompt(
        chunk_summaries: List[str],
        ratio: str = "short"
    ) -> str:
        """多块摘要聚合提示词"""
        summaries_text = "\n---\n".join([
            f"[块{i+1}] {s}" for i, s in enumerate(chunk_summaries)
        ])

        return f"""你是一个专业的内容摘要聚合助手。以下是一篇长文档各个部分的摘要，请将它们整合为一个完整的摘要。

聚合要求：
1. 消除重复内容，保留差异化信息
2. 按原文的逻辑顺序组织
3. 如果各部分有逻辑递进关系，在摘要中体现出来
4. {"用 2-3 句话给出全文核心摘要" if ratio == "short" else "给出 1 个完整段落（200-300字）的核心摘要"}

各个部分摘要：
{summaries_text}
"""

    @staticmethod
    def key_points_prompt(text: str) -> str:
        """关键信息提取提示词"""
        return f"""请从以下文本中提取关键信息。

按以下分类提取：
1. **核心观点** (opinion)：作者的核心论点或结论，最多 5 条
2. **关键数据** (data)：引用的数据、指标、统计结果
3. **实体引用** (entity)：提到的重要人物、组织、技术、产品名称
4. **行动项** (action)：如果有的话，建议的行动步骤或待办事项

以 JSON 格式输出，格式为：
{{
    "key_points": [
        {{"text": "内容", "category": "opinion"}},
        {{"text": "数据内容", "category": "data"}}
    ]
}}

文本内容：
{text[:10000]}
"""


# === Block 6 (python) ===
class SummarizerEngine:
    """核心摘要引擎"""

    def __init__(self, llm: LLMClient, chunker: Optional[SmartTextChunker] = None):
        self.llm = llm
        self.chunker = chunker or SmartTextChunker(max_chunk_size=2000)

    def summarize(
        self,
        text: str,
        strategy: str = "hierarchical",
        ratio: str = "medium",
        extract_key_points: bool = True
    ) -> SummaryResult:
        """执行摘要"""
        total_tokens = 0

        # Step 1: 文本分块
        chunks = self.chunker.chunk(text)

        if strategy == "extractive":
            result = self._extractive_summarize(text, ratio)
            total_tokens += self.llm.count_tokens(text)

        elif strategy == "abstractive" and len(chunks) <= 3:
            # 短文本直接生成式摘要
            result = self._direct_abstractive(text, ratio)
            total_tokens += self.llm.count_tokens(text) + 500

        else:
            # 分层式摘要（默认策略）
            result = self._hierarchical_summarize(chunks, ratio)
            # 估算 token 消耗
            for c in chunks:
                total_tokens += self.llm.count_tokens(c.text)
            total_tokens += 500 * len(chunks)  # 回复 token

        # Step 3: 关键信息提取（可选）
        key_points = []
        if extract_key_points:
            try:
                kp_response = self.llm.chat([
                    {"role": "system", "content": "你是一个信息提取专家。"},
                    {"role": "user", "content": SummaryPrompts.key_points_prompt(text[:15000])}
                ], max_tokens=1024)
                total_tokens += self.llm.count_tokens(text[:15000]) + 1024

                kp_data = json.loads(kp_response.strip().strip("


# === Block 7 (python) ===
# 初始化
llm = LLMClient(
    provider="siliconflow",  # 或 "openai", "deepseek"
    api_key="your-api-key",
    model="Qwen/Qwen2.5-7B-Instruct"  # 或其他支持的模型
)

engine = SummarizerEngine(llm)

# 待摘要文本
long_text = """
# 大模型技术发展综述

## 引言

2024年是大模型技术的成熟之年。……（省略长文本）……

## 技术突破

### 架构创新

MoE（Mixture of Experts）架构在2024年得到广泛应用。DeepSeek-V2 等模型采用 MoE 架构后，

### 训练方法

RLHF 和 DPO 成为主流对齐技术。……

## 应用场景

大模型在代码生成、内容创作、客服系统等场景中展现出强大能力。……

## 未来展望

多模态融合、Agent 自主决策、长上下文窗口是三大发展方向。……
"""

result = engine.summarize(
    text=long_text,
    strategy="hierarchical",
    ratio="short",
    extract_key_points=True
)

# 查看结果
print("=" * 50)
print("短摘要:", result.short_summary)
print("=" * 50)
print("详细摘要:")
print(result.detailed_summary[:500])
print("=" * 50)
print("关键信息:")
for kp in result.key_points:
    print(f"  [{kp.category}] {kp.text}")
print("=" * 50)
print(f"处理块数: {result.chunks_count}")
print(f"Token消耗: {result.tokens_consumed}")


# === Block 8 (python) ===
class StreamingSummarizer(SummarizerEngine):
    def summarize_stream(self, text: str, ratio: str = "medium"):
        """流式输出摘要过程"""
        chunks = self.chunker.chunk(text)
        yield {"type": "progress", "message": f"分块完成: {len(chunks)} 块"}

        chunk_summaries = []
        for i, chunk in enumerate(chunks):
            if len(chunk.text.strip()) < 20:
                continue

            yield {"type": "progress",
                   "message": f"正在处理第 {i+1}/{len(chunks)} 块..."}

            summary = self.llm.chat(..., max_tokens=512)
            chunk_summaries.append(summary)
            yield {"type": "chunk_done", "index": i, "summary": summary}

        yield {"type": "progress", "message": "正在聚合摘要..."}
        detailed = self.llm.chat(...)

        yield {"type": "result", "detailed": detailed}


# === Block 9 (python) ===
def summarize_with_lang(self, text: str, lang: str = "zh"):
    lang_map = {
        "zh": "用中文输出摘要",
        "en": "Output the summary in English",
        "ja": "日本語で要約を出力してください"
    }
    prompt = f"{self._base_prompt(text)}\n\n{lang_map.get(lang, lang_map['zh'])}"
    ...


# === Block 10 (python) ===
def evaluate_summary(original: str, summary: str) -> Dict:
    """评估摘要质量"""
    prompt = f"""评估以下摘要的质量，按1-10分打分：

指标：
1. content_coverage: 覆盖原文关键信息的程度
2. conciseness: 简洁程度，是否有冗余
3. faithfulness: 忠实度，是否包含原文没有的信息
4. readability: 流畅度，是否自然易读

原文：{original[:2000]}
摘要：{summary[:1000]}

返回 JSON：{{"content_coverage": 8, ...}}"""

    response = llm.chat([{"role": "user", "content": prompt}], max_tokens=256)
    return json.loads(response.strip().strip("


# === Block 11 (python) ===
from concurrent.futures import ThreadPoolExecutor, as_completed


def batch_summarize(docs: List[Dict], engine: SummarizerEngine,
                    max_workers: int = 4) -> List[SummaryResult]:
    """批量处理多篇文档摘要"""
    results = [None] * len(docs)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_map = {}
        for i, doc in enumerate(docs):
            future = executor.submit(
                engine.summarize,
                text=doc["text"],
                ratio=doc.get("ratio", "medium"),
                extract_key_points=doc.get("extract_kp", True)
            )
            future_map[future] = i

        for future in as_completed(future_map):
            idx = future_map[future]
            try:
                results[idx] = future.result()
            except Exception as e:
                print(f"文档 {idx} 摘要失败: {e}")
                results[idx] = None

    return [r for r in results if r is not None]


# === Block 12 (python) ===
import hashlib
import diskcache


class CachedSummarizer(SummarizerEngine):
    """带缓存的摘要引擎"""

    def __init__(self, llm: LLMClient, cache_dir: str = "/tmp/summary_cache"):
        super().__init__(llm)
        self.cache = diskcache.Cache(cache_dir)

    def summarize(self, text: str, **kwargs) -> SummaryResult:
        # 生成缓存 key：文本哈希 + 策略参数
        cache_key = hashlib.md5(
            (text[:200] + str(kwargs)).encode()
        ).hexdigest()

        if cache_key in self.cache:
            return self.cache[cache_key]

        result = super().summarize(text, **kwargs)
        self.cache.set(cache_key, result, expire=86400 * 7)  # 7天过期
        return result


# === Block 13 (bash) ===
git clone https://github.com/your-org/summary-engine
cd summary-engine
python3 example.py  # 运行完整示例

