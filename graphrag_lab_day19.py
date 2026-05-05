#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LAB DAY 19: XÂY DỰNG HỆ THỐNG GRAPHRAG VỚI TECH COMPANY CORPUS
Ngày thực hiện: 2026-05-05

Yêu cầu:
    pip install networkx matplotlib openai pandas python-dotenv
"""

# %% [markdown]
# # LAB DAY 19: GraphRAG với Tech Company Corpus
#
# **Mục tiêu:**
# - Trích xuất thực thể (Entity) và quan hệ (Relation) bằng LLM
# - Xây dựng đồ thị tri thức với NetworkX
# - Thực thi truy vấn đa bước (2-hop GraphRAG)
# - So sánh Flat RAG vs GraphRAG trên 20 câu hỏi benchmark

# =============================================================================
# PHẦN 1: CÀI ĐẶT VÀ IMPORT
# =============================================================================

# %% Cell 1 - Imports
import os
import json
import time
import re
import math
import networkx as nx
import matplotlib
matplotlib.use("Agg")   # đổi thành "TkAgg" nếu muốn pop-up cửa sổ
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import pandas as pd
from collections import Counter
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()  # đọc .env trong thư mục hiện tại

from openai import OpenAI

# ---------- Khởi tạo OpenAI client ----------
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
if not OPENAI_API_KEY:
    raise EnvironmentError(
        "Chưa có API key. Hãy điền OPENAI_API_KEY vào file .env rồi chạy lại."
    )

client = OpenAI(api_key=OPENAI_API_KEY)
MODEL  = "gpt-4o-mini"   # đổi thành "gpt-4o" nếu cần độ chính xác cao hơn

# Theo dõi chi phí
total_tokens = {"input": 0, "output": 0}
total_time   = {"extraction": 0.0, "flat_rag": 0.0, "graph_rag": 0.0}

print(f"[{datetime.now():%H:%M:%S}] Khởi tạo hoàn tất. Model: {MODEL}")


# =============================================================================
# PHẦN 2: TECH COMPANY CORPUS
# =============================================================================

# %% Cell 2 - Corpus
TECH_CORPUS = [
    {
        "id": "doc01",
        "title": "OpenAI – Lịch sử và Phát triển",
        "text": (
            "OpenAI được thành lập năm 2015 bởi Sam Altman, Greg Brockman, Ilya Sutskever, "
            "Wojciech Zaremba, John Schulman và Elon Musk. Công ty có trụ sở tại San Francisco, California. "
            "OpenAI phát triển GPT-4, DALL-E 3, Whisper, Codex và ChatGPT. "
            "Microsoft đầu tư 13 tỷ đô la vào OpenAI năm 2023 và tích hợp công nghệ OpenAI "
            "vào Azure, Office 365 và GitHub Copilot. "
            "OpenAI ra mắt ChatGPT vào tháng 11/2022 và đạt 100 triệu người dùng chỉ trong 2 tháng."
        ),
    },
    {
        "id": "doc02",
        "title": "Google – Tập đoàn Công nghệ Toàn cầu",
        "text": (
            "Google được thành lập năm 1998 bởi Larry Page và Sergey Brin tại Đại học Stanford. "
            "Google thuộc tập đoàn mẹ Alphabet Inc., được thành lập năm 2015. "
            "Sundar Pichai là CEO của Google và Alphabet. "
            "Google phát triển TensorFlow, Google Brain, Search, Gmail, YouTube và Android. "
            "Google mua lại DeepMind năm 2014 với giá 500 triệu đô la. "
            "Google đầu tư 300 triệu đô la vào Anthropic."
        ),
    },
    {
        "id": "doc03",
        "title": "Microsoft – Từ Windows đến AI",
        "text": (
            "Microsoft được thành lập năm 1975 bởi Bill Gates và Paul Allen tại Albuquerque, New Mexico. "
            "Satya Nadella là CEO hiện tại của Microsoft từ năm 2014. "
            "Microsoft phát triển Azure, Windows, Office 365, Teams và Xbox. "
            "Microsoft mua lại GitHub năm 2018 với giá 7.5 tỷ đô la và LinkedIn năm 2016 với giá 26.2 tỷ đô la. "
            "Microsoft đầu tư 13 tỷ đô la vào OpenAI và tích hợp Azure OpenAI Service."
        ),
    },
    {
        "id": "doc04",
        "title": "Meta – Mạng xã hội và AI",
        "text": (
            "Meta Platforms (trước đây là Facebook) được thành lập năm 2004 bởi Mark Zuckerberg tại Harvard University. "
            "Meta phát triển LLaMA, LLaMA 2, PyTorch, Horizon Worlds và React Native. "
            "Meta mua lại Instagram năm 2012 với giá 1 tỷ đô la và WhatsApp năm 2014 với giá 19 tỷ đô la. "
            "Yann LeCun là Chief AI Scientist của Meta, người đoạt giải Turing Award năm 2018. "
            "Meta đổi tên từ Facebook vào tháng 10/2021 khi công bố chiến lược metaverse."
        ),
    },
    {
        "id": "doc05",
        "title": "Amazon và AWS",
        "text": (
            "Amazon được thành lập năm 1994 bởi Jeff Bezos tại Seattle, Washington. "
            "Andy Jassy là CEO hiện tại của Amazon từ năm 2021, trước đó là CEO của AWS. "
            "Amazon Web Services (AWS) được ra mắt năm 2006, cung cấp EC2, S3, SageMaker, Lambda và Bedrock. "
            "Amazon đầu tư 4 tỷ đô la vào Anthropic năm 2023 và tích hợp Claude vào Bedrock. "
            "Amazon mua lại Whole Foods năm 2017 với giá 13.7 tỷ đô la và MGM năm 2022 với giá 8.5 tỷ đô la."
        ),
    },
    {
        "id": "doc06",
        "title": "Apple – Innovation và Ecosystem",
        "text": (
            "Apple được thành lập năm 1976 bởi Steve Jobs, Steve Wozniak và Ronald Wayne tại Cupertino, California. "
            "Tim Cook là CEO Apple từ năm 2011 sau khi Steve Jobs qua đời vì ung thư tuyến tụy. "
            "Apple phát triển iPhone, Mac, iPad, Apple Watch, iOS, macOS và visionOS. "
            "Apple Silicon M-series chip sử dụng kiến trúc ARM, được thiết kế nội bộ bởi Apple. "
            "Apple có thị trường vốn hóa vượt 3 nghìn tỷ đô la."
        ),
    },
    {
        "id": "doc07",
        "title": "DeepMind – AI Research của Google",
        "text": (
            "DeepMind là công ty AI của Anh được thành lập năm 2010 bởi Demis Hassabis, Shane Legg "
            "và Mustafa Suleyman tại London. "
            "Google mua lại DeepMind năm 2014. "
            "DeepMind phát triển AlphaGo, AlphaFold, AlphaStar, WaveNet và Gemini. "
            "AlphaFold đã giải quyết bài toán protein folding năm 2020, được Science bình chọn là đột phá của thập kỷ. "
            "Mustafa Suleyman rời DeepMind năm 2022, đồng sáng lập Inflection AI với Reid Hoffman, "
            "sau đó gia nhập Microsoft làm CEO của Microsoft AI năm 2024."
        ),
    },
    {
        "id": "doc08",
        "title": "NVIDIA – Hạ tầng AI Toàn cầu",
        "text": (
            "NVIDIA được thành lập năm 1993 bởi Jensen Huang, Chris Malachowsky và Curtis Priem "
            "tại Santa Clara, California. "
            "Jensen Huang là CEO hiện tại và đồng sáng lập của NVIDIA. "
            "NVIDIA phát triển GPU A100, H100, RTX series, CUDA platform và NIM microservices. "
            "NVIDIA hợp tác với Microsoft để cung cấp H100 GPU trên Azure. "
            "OpenAI sử dụng hàng chục nghìn NVIDIA H100 GPU để huấn luyện GPT-4. "
            "NVIDIA mua lại Mellanox năm 2020 với giá 6.9 tỷ đô la. "
            "NVIDIA vượt 3 nghìn tỷ đô la vốn hóa năm 2024."
        ),
    },
    {
        "id": "doc09",
        "title": "Anthropic – Safety-focused AI",
        "text": (
            "Anthropic được thành lập năm 2021 bởi Dario Amodei, Daniela Amodei, Tom Brown, Chris Olah "
            "và các cựu nhân viên OpenAI. "
            "Anthropic phát triển Claude AI assistant, Claude 3 Opus, Sonnet, Haiku và Constitutional AI technique. "
            "Amazon đầu tư 4 tỷ đô la vào Anthropic năm 2023, là khoản đầu tư lớn nhất của Amazon vào AI. "
            "Google đầu tư 300 triệu đô la vào Anthropic. "
            "Anthropic được định giá 18 tỷ đô la năm 2024. "
            "Anthropic có trụ sở tại San Francisco và tập trung vào nghiên cứu an toàn AI."
        ),
    },
    {
        "id": "doc10",
        "title": "Hugging Face – Nền tảng AI Cộng đồng",
        "text": (
            "Hugging Face được thành lập năm 2016 bởi Clément Delangue, Julien Chaumond và Thomas Wolf tại New York. "
            "Hugging Face phát triển Transformers library, Diffusers, PEFT, Datasets và Model Hub. "
            "Salesforce, Google và NVIDIA đầu tư vào Hugging Face. "
            "Hugging Face hợp tác với AWS để tích hợp models vào SageMaker. "
            "Hugging Face có hơn 500,000 models và 150,000 datasets trên platform. "
            "Được định giá 4.5 tỷ đô la năm 2023."
        ),
    },
    {
        "id": "doc11",
        "title": "Sam Altman và OpenAI",
        "text": (
            "Sam Altman là CEO của OpenAI từ năm 2019. Trước đó ông là Chủ tịch Y Combinator từ 2014-2019. "
            "Sam Altman đầu tư vào Stripe, Reddit, Airbnb và nhiều startup công nghệ khác khi ở Y Combinator. "
            "Tháng 11/2023, Sam Altman bị sa thải bởi ban giám đốc OpenAI với lý do thiếu minh bạch. "
            "Microsoft và hơn 700 nhân viên OpenAI đã ủng hộ Sam Altman, "
            "dẫn đến việc ông được tái bổ nhiệm sau 5 ngày. "
            "Sam Altman hiện đang thực hiện dự án chip AI Stargate với SoftBank và Oracle."
        ),
    },
    {
        "id": "doc12",
        "title": "Elon Musk và AI",
        "text": (
            "Elon Musk đồng sáng lập OpenAI năm 2015 cùng Sam Altman, đóng góp 100 triệu đô la ban đầu. "
            "Elon Musk rời khỏi ban giám đốc OpenAI năm 2018 do bất đồng về chiến lược phát triển. "
            "Elon Musk thành lập xAI năm 2023 và phát triển Grok AI assistant tích hợp vào X (Twitter). "
            "Elon Musk mua lại Twitter năm 2022 với giá 44 tỷ đô la và đổi tên thành X. "
            "Elon Musk là CEO của Tesla và SpaceX. SpaceX được thành lập năm 2002."
        ),
    },
    {
        "id": "doc13",
        "title": "Framework và Tools AI",
        "text": (
            "PyTorch được phát triển bởi Meta (Facebook) AI Research và ra mắt năm 2016. "
            "PyTorch được sử dụng bởi OpenAI (huấn luyện GPT-4), Anthropic (huấn luyện Claude) "
            "và hầu hết các tổ chức AI. "
            "PyTorch Foundation được chuyển sang Linux Foundation quản lý từ năm 2022. "
            "TensorFlow được phát triển bởi Google Brain team và ra mắt năm 2015, "
            "là framework cạnh tranh với PyTorch. "
            "JAX là framework AI mới hơn của Google, được DeepMind và Google Research sử dụng rộng rãi."
        ),
    },
    {
        "id": "doc14",
        "title": "GitHub Copilot và Code AI",
        "text": (
            "GitHub Copilot được phát triển bởi Microsoft và OpenAI, ra mắt năm 2021. "
            "GitHub Copilot sử dụng mô hình Codex của OpenAI dựa trên GPT-4 để sinh code tự động. "
            "GitHub được Microsoft mua lại năm 2018 và hiện có hơn 100 triệu developer. "
            "Amazon CodeWhisperer (nay là Amazon Q Developer) là đối thủ cạnh tranh trực tiếp của GitHub Copilot. "
            "Google ra mắt Gemini Code Assist để cạnh tranh với GitHub Copilot."
        ),
    },
    {
        "id": "doc15",
        "title": "Gemini – AI Multimodal của Google",
        "text": (
            "Gemini là mô hình AI multimodal của Google DeepMind, ra mắt tháng 12/2023. "
            "Gemini Ultra đạt điểm 90% trong benchmark MMLU, vượt qua GPT-4 (87.5%) lần đầu tiên. "
            "Google tích hợp Gemini vào Google Search, Google Workspace, Android và Google Cloud. "
            "Gemini được phát triển bởi đội ngũ kết hợp từ Google Brain và DeepMind "
            "dưới sự lãnh đạo của Demis Hassabis. "
            "Gemini có 3 phiên bản: Ultra, Pro và Nano, phù hợp với các use case khác nhau."
        ),
    },
]

print(f"Corpus gồm {len(TECH_CORPUS)} tài liệu đã sẵn sàng.")


# =============================================================================
# PHẦN 3: TRÍCH XUẤT THỰC THỂ VÀ QUAN HỆ (INDEXING)
# =============================================================================

# %% Cell 3 - Entity & Relation Extraction

EXTRACTION_PROMPT = """\
Phân tích đoạn văn bản sau và trích xuất thực thể và quan hệ.

**Văn bản:**
{text}

**Hướng dẫn:**
- ENTITIES: Tên người, công ty, sản phẩm, công nghệ, tổ chức, địa điểm, năm
- RELATIONS: Quan hệ giữa các thực thể theo format (subject, PREDICATE, object)
- Các loại quan hệ hợp lệ: FOUNDED_BY, FOUNDED_IN, CEO_OF, DEVELOPED_BY,
  ACQUIRED_BY, INVESTED_IN, WORKS_AT, PART_OF, COMPETES_WITH, USES,
  HEADQUARTERED_IN, PARTNERED_WITH, RENAMED_TO

**Trả lời đúng định dạng JSON sau (chỉ JSON, không văn bản khác):**
{{
  "entities": [
    {{"name": "tên thực thể", "type": "PERSON|COMPANY|PRODUCT|TECHNOLOGY|ORGANIZATION|YEAR|LOCATION"}}
  ],
  "relations": [
    {{"subject": "thực thể 1", "predicate": "RELATION_TYPE", "object": "thực thể 2"}}
  ]
}}"""


def _call_openai(prompt: str, max_tokens: int = 2000, timer_key: str = "") -> str:
    """Gọi OpenAI API và cập nhật bộ đếm token/thời gian."""
    t0 = time.time()
    response = client.chat.completions.create(
        model=MODEL,
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    elapsed = time.time() - t0

    total_tokens["input"]  += response.usage.prompt_tokens
    total_tokens["output"] += response.usage.completion_tokens
    if timer_key:
        total_time[timer_key] += elapsed

    return response.choices[0].message.content.strip()


def _parse_json(raw: str) -> dict:
    """Trích JSON từ phản hồi (xử lý cả markdown code-block)."""
    raw = raw.strip()
    for marker in ("```json", "```"):
        if marker in raw:
            raw = raw.split(marker, 1)[1]
            raw = raw.rsplit("```", 1)[0].strip()
            break
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {}


def extract_entities_and_relations(doc: dict) -> dict:
    """Trích xuất thực thể và quan hệ từ một tài liệu."""
    raw = _call_openai(
        EXTRACTION_PROMPT.format(text=doc["text"]),
        max_tokens=2000,
        timer_key="extraction",
    )
    result = _parse_json(raw)
    result["doc_id"] = doc["id"]
    result.setdefault("entities", [])
    result.setdefault("relations", [])
    return result


def run_indexing(corpus: list, verbose: bool = True) -> list:
    """Chạy entity extraction trên toàn bộ corpus."""
    all_data = []
    for i, doc in enumerate(corpus):
        if verbose:
            print(f"  [{i+1:02d}/{len(corpus)}] {doc['id']} – {doc['title']} ...", end=" ")
        data = extract_entities_and_relations(doc)
        n_ent = len(data["entities"])
        n_rel = len(data["relations"])
        if verbose:
            print(f"{n_ent} entities, {n_rel} relations")
        all_data.append(data)
    return all_data


# =============================================================================
# PHẦN 4: XÂY DỰNG ĐỒ THỊ (GRAPH CONSTRUCTION)
# =============================================================================

# %% Cell 4 - Build NetworkX Graph

def _normalize(name: str) -> str:
    """Chuẩn hóa tên thực thể để khử trùng lặp."""
    return name.strip().lower()


def build_knowledge_graph(extracted_data: list) -> nx.DiGraph:
    """
    Xây dựng đồ thị tri thức từ dữ liệu đã trích xuất.

    Deduplication quan trọng vì cùng một thực thể có thể xuất hiện với nhiều
    cách viết khác nhau (ví dụ: "OpenAI" vs "OpenAI Inc."). Nếu không khử
    trùng, đồ thị sẽ bị phân mảnh và BFS traversal sẽ bỏ sót kết nối.
    """
    G = nx.DiGraph()
    canonical: dict[str, str] = {}   # lowercase → canonical name

    for doc_data in extracted_data:
        doc_id = doc_data["doc_id"]

        # --- Thêm nodes ---
        for ent in doc_data["entities"]:
            name  = ent["name"].strip()
            etype = ent.get("type", "UNKNOWN")
            key   = _normalize(name)

            if key not in canonical:
                canonical[key] = name
            cname = canonical[key]

            if not G.has_node(cname):
                G.add_node(cname, type=etype, doc_ids=[doc_id])
            else:
                if doc_id not in G.nodes[cname].get("doc_ids", []):
                    G.nodes[cname]["doc_ids"].append(doc_id)

        # --- Thêm edges ---
        for rel in doc_data["relations"]:
            subj_raw = rel.get("subject", "").strip()
            pred     = rel.get("predicate", "RELATED_TO").strip().upper()
            obj_raw  = rel.get("object", "").strip()

            if not subj_raw or not obj_raw:
                continue

            subj = canonical.get(_normalize(subj_raw), subj_raw)
            obj  = canonical.get(_normalize(obj_raw),  obj_raw)

            for node in (subj, obj):
                if not G.has_node(node):
                    G.add_node(node, type="UNKNOWN", doc_ids=[doc_id])

            G.add_edge(subj, obj, relation=pred, doc_id=doc_id)

    return G


def print_graph_stats(G: nx.DiGraph):
    print(f"\n📊 Thống kê đồ thị:")
    print(f"   Nodes (thực thể)  : {G.number_of_nodes()}")
    print(f"   Edges (quan hệ)   : {G.number_of_edges()}")
    print(f"   Weakly connected  : {nx.number_weakly_connected_components(G)}")
    degree_sorted = sorted(G.degree(), key=lambda x: x[1], reverse=True)[:10]
    print("   Top 10 nút (degree):")
    for node, deg in degree_sorted:
        ntype = G.nodes[node].get("type", "?")
        print(f"     {deg:3d} | [{ntype:12s}] {node}")


# =============================================================================
# PHẦN 5: TRỰC QUAN HÓA ĐỒ THỊ
# =============================================================================

# %% Cell 5 - Visualize

COLOR_MAP = {
    "PERSON":       "#FF6B6B",
    "COMPANY":      "#4ECDC4",
    "PRODUCT":      "#45B7D1",
    "TECHNOLOGY":   "#96CEB4",
    "ORGANIZATION": "#FFEAA7",
    "YEAR":         "#DDA0DD",
    "LOCATION":     "#F0A500",
    "UNKNOWN":      "#BDC3C7",
}


def visualize_graph(
    G: nx.DiGraph,
    title: str = "Tech Company Knowledge Graph",
    save_path: str = "knowledge_graph.png",
    max_nodes: int = 80,
):
    """Trực quan hóa đồ thị tri thức và lưu ảnh."""
    if G.number_of_nodes() > max_nodes:
        top_nodes = [n for n, _ in
                     sorted(G.degree(), key=lambda x: x[1], reverse=True)[:max_nodes]]
        sub_G = G.subgraph(top_nodes)
    else:
        sub_G = G

    fig, ax = plt.subplots(figsize=(24, 18))

    node_colors = [
        COLOR_MAP.get(sub_G.nodes[n].get("type", "UNKNOWN"), "#BDC3C7")
        for n in sub_G.nodes()
    ]

    pos = nx.spring_layout(sub_G, k=2.5, iterations=80, seed=42)

    nx.draw_networkx_nodes(sub_G, pos, node_color=node_colors,
                           node_size=900, alpha=0.9, ax=ax)
    nx.draw_networkx_labels(sub_G, pos, font_size=6.5,
                            font_weight="bold", ax=ax)
    nx.draw_networkx_edges(sub_G, pos, edge_color="#555555",
                           arrows=True, arrowsize=12, width=0.6,
                           alpha=0.55, connectionstyle="arc3,rad=0.08", ax=ax)
    edge_labels = {(u, v): d.get("relation", "")
                   for u, v, d in sub_G.edges(data=True)}
    nx.draw_networkx_edge_labels(sub_G, pos, edge_labels,
                                 font_size=4.5, alpha=0.75, ax=ax)

    legend_handles = [
        mpatches.Patch(color=COLOR_MAP[t], label=t)
        for t in ("PERSON", "COMPANY", "PRODUCT", "TECHNOLOGY",
                  "ORGANIZATION", "YEAR", "LOCATION")
    ]
    ax.legend(handles=legend_handles, loc="upper left", fontsize=9,
              title="Entity Type", title_fontsize=10)
    ax.set_title(title, fontsize=18, fontweight="bold", pad=20)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✓ Đồ thị đã được lưu: {save_path}")


# =============================================================================
# PHẦN 6: FLAT RAG (TF-IDF + LLM)
# =============================================================================

# %% Cell 6 - Flat RAG

def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def build_tfidf_index(corpus: list) -> list[dict]:
    """Xây dựng chỉ mục TF-IDF cho corpus."""
    tf_list = []
    for doc in corpus:
        tokens = _tokenize(doc["text"])
        tf     = Counter(tokens)
        total  = max(len(tokens), 1)
        tf_list.append({k: v / total for k, v in tf.items()})

    N        = len(corpus)
    all_terms = set(t for tf in tf_list for t in tf)
    idf = {
        term: math.log((N + 1) / (sum(1 for tf in tf_list if term in tf) + 1)) + 1
        for term in all_terms
    }

    return [
        {term: tf_val * idf[term] for term, tf_val in tf.items()}
        for tf in tf_list
    ]


def _cosine_sim(v1: dict, v2: dict) -> float:
    common = set(v1) & set(v2)
    if not common:
        return 0.0
    dot  = sum(v1[k] * v2[k] for k in common)
    mag1 = math.sqrt(sum(x * x for x in v1.values()))
    mag2 = math.sqrt(sum(x * x for x in v2.values()))
    return dot / (mag1 * mag2) if mag1 and mag2 else 0.0


def flat_rag_query(question: str, corpus: list, tfidf_index: list,
                   top_k: int = 3) -> str:
    """Flat RAG: TF-IDF retrieval → LLM answer."""
    q_tf_raw = Counter(_tokenize(question))
    q_total  = max(len(q_tf_raw), 1)
    q_tfidf  = {k: v / q_total for k, v in q_tf_raw.items()}

    sims     = [(i, _cosine_sim(q_tfidf, tfidf)) for i, tfidf in enumerate(tfidf_index)]
    sims.sort(key=lambda x: x[1], reverse=True)
    top_docs = [corpus[i] for i, _ in sims[:top_k]]

    context = "\n\n".join(
        f"[Tài liệu {i+1}: {doc['title']}]\n{doc['text']}"
        for i, doc in enumerate(top_docs)
    )

    prompt = (
        "Dựa vào các tài liệu dưới đây, hãy trả lời câu hỏi một cách chính xác và ngắn gọn.\n"
        "Nếu thông tin không có trong tài liệu, hãy nói rõ điều đó.\n\n"
        f"TÀI LIỆU:\n{context}\n\nCÂU HỎI: {question}\n\nTrả lời:"
    )

    return _call_openai(prompt, max_tokens=500, timer_key="flat_rag")


# =============================================================================
# PHẦN 7: GRAPHRAG (2-HOP BFS + LLM)
# =============================================================================

# %% Cell 7 - GraphRAG

def _extract_query_entities(question: str) -> list[str]:
    """Dùng LLM để trích xuất thực thể chính trong câu hỏi."""
    raw = _call_openai(
        f"Liệt kê các tên riêng (người, công ty, sản phẩm, công nghệ) chính trong câu hỏi sau.\n"
        f"Câu hỏi: {question}\n\n"
        f"Trả lời chỉ JSON array, ví dụ: [\"OpenAI\", \"GPT-4\"]. Không có văn bản khác.",
        max_tokens=150,
    )
    result = _parse_json(raw)
    if isinstance(result, list):
        return result
    # fallback: từ viết hoa
    return re.findall(r"\b[A-ZÁÀẢÃẠ][a-záàảãạ]+(?:\s+[A-ZÁÀẢÃẠ][a-záàảãạ]+)*", question)


def _find_seed_nodes(G: nx.DiGraph, entities: list[str]) -> list[str]:
    """Ánh xạ thực thể câu hỏi sang nodes trong đồ thị (fuzzy match)."""
    graph_nodes = list(G.nodes())
    seeds = []
    for ent in entities:
        ent_lower = ent.lower()
        for node in graph_nodes:
            if ent_lower in node.lower() or node.lower() in ent_lower:
                seeds.append(node)
                break
        else:
            words = [w for w in ent_lower.split() if len(w) > 2]
            for node in graph_nodes:
                if any(w in node.lower() for w in words):
                    seeds.append(node)
    return list(set(seeds))


def bfs_traverse(G: nx.DiGraph, seed_nodes: list[str], hops: int = 2):
    """
    BFS trên đồ thị từ seed nodes trong phạm vi n-hop.

    Khác với vector search (tìm kiếm theo ngữ nghĩa), BFS đi theo các
    quan hệ có cấu trúc, cho phép suy luận chuỗi:
        Meta → OWNS → Instagram  (hop 1)
        Meta → DEVELOPED_BY → PyTorch  (hop 1)
    """
    visited = set()
    triples = []
    current = set(seed_nodes)

    for _ in range(hops):
        nxt = set()
        for node in current:
            if node in visited:
                continue
            visited.add(node)
            for nbr in G.successors(node):
                rel = G.edges[node, nbr].get("relation", "RELATED_TO")
                triples.append(f"({node}) --[{rel}]--> ({nbr})")
                nxt.add(nbr)
            for pre in G.predecessors(node):
                rel = G.edges[pre, node].get("relation", "RELATED_TO")
                triples.append(f"({pre}) --[{rel}]--> ({node})")
                nxt.add(pre)
        current = nxt - visited

    return list(dict.fromkeys(triples))[:60], list(visited)


def graph_rag_query(question: str, G: nx.DiGraph, corpus: list) -> str:
    """
    GraphRAG:
      1. Trích xuất thực thể từ câu hỏi
      2. Tìm seed nodes trong đồ thị
      3. BFS 2-hop → graph triples
      4. Lấy đoạn văn gốc liên quan
      5. Trả lời với LLM
    """
    entities    = _extract_query_entities(question)
    seed_nodes  = _find_seed_nodes(G, entities)
    triples, visited_nodes = bfs_traverse(G, seed_nodes, hops=2)

    relevant_texts = []
    for doc in corpus:
        if any(n.lower() in doc["text"].lower() for n in visited_nodes[:8]):
            relevant_texts.append(f"[{doc['title']}]\n{doc['text']}")
        if len(relevant_texts) >= 3:
            break

    graph_ctx = "\n".join(triples) if triples else "(Không tìm thấy thực thể trong đồ thị)"
    doc_ctx   = "\n\n".join(relevant_texts)

    prompt = (
        "Bạn là AI với khả năng suy luận đa bước trên đồ thị tri thức.\n\n"
        f"**GRAPH TRIPLES (quan hệ đã trích xuất từ đồ thị):**\n{graph_ctx}\n\n"
        + (f"**TÀI LIỆU BỔ SUNG:**\n{doc_ctx}\n\n" if doc_ctx else "")
        + f"**CÂU HỎI:** {question}\n\n"
        "Dựa vào graph triples, hãy trả lời câu hỏi. Nếu cần suy luận qua nhiều bước hãy "
        "thực hiện từng bước một cách rõ ràng.\n\nTrả lời:"
    )

    return _call_openai(prompt, max_tokens=600, timer_key="graph_rag")


# =============================================================================
# PHẦN 8: 20 CÂU HỎI BENCHMARK
# =============================================================================

# %% Cell 8 - Benchmark

BENCHMARK = [
    # ── Multi-hop (cần graph traversal) ──────────────────────────────────────
    {"id":  1, "type": "multi-hop",
     "question": "CEO của công ty mua lại DeepMind cũng đã đầu tư vào Anthropic không?",
     "key":      "Google/Sundar Pichai mua DeepMind và đầu tư 300 triệu vào Anthropic."},
    {"id":  2, "type": "multi-hop",
     "question": "Framework AI nào được phát triển bởi công ty sở hữu Instagram?",
     "key":      "PyTorch và LLaMA – Meta sở hữu Instagram."},
    {"id":  3, "type": "multi-hop",
     "question": "Người đồng sáng lập DeepMind nào sau đó trở thành CEO bộ phận AI tại Microsoft?",
     "key":      "Mustafa Suleyman – CEO Microsoft AI năm 2024."},
    {"id":  4, "type": "multi-hop",
     "question": "Công ty đầu tư vào OpenAI cũng mua lại GitHub với giá bao nhiêu?",
     "key":      "Microsoft đầu tư vào OpenAI, mua GitHub $7.5 tỷ."},
    {"id":  5, "type": "multi-hop",
     "question": "GPU của công ty nào được OpenAI dùng để huấn luyện GPT-4 và CEO là ai?",
     "key":      "NVIDIA H100 GPU; CEO Jensen Huang."},
    {"id":  6, "type": "multi-hop",
     "question": "Mô hình AI của Google vượt GPT-4 trong MMLU là gì, ai lãnh đạo phát triển?",
     "key":      "Gemini Ultra; Demis Hassabis."},
    {"id":  7, "type": "multi-hop",
     "question": "Sau khi rời OpenAI, Elon Musk phân phối AI của mình qua nền tảng nào?",
     "key":      "xAI/Grok qua X (Twitter)."},
    {"id":  8, "type": "multi-hop",
     "question": "Giải pháp code AI nào của Microsoft cạnh tranh trực tiếp với sản phẩm AI của Amazon?",
     "key":      "GitHub Copilot vs Amazon CodeWhisperer/Q Developer."},
    {"id":  9, "type": "multi-hop",
     "question": "Người đoạt giải Turing Award làm tại Meta là ai và liên quan đến framework nào?",
     "key":      "Yann LeCun – PyTorch."},
    {"id": 10, "type": "multi-hop",
     "question": "Thư viện Hugging Face tích hợp vào cloud của công ty đầu tư 4 tỷ vào Anthropic?",
     "key":      "Hugging Face → AWS SageMaker; Amazon đầu tư 4 tỷ vào Anthropic."},
    {"id": 11, "type": "multi-hop",
     "question": "Công ty sở hữu DeepMind và đầu tư vào Anthropic, CEO là ai?",
     "key":      "Google/Alphabet; Sundar Pichai."},
    {"id": 12, "type": "multi-hop",
     "question": "Framework AI được Meta phát triển đang được Anthropic dùng để huấn luyện Claude?",
     "key":      "PyTorch."},
    # ── Single-hop ────────────────────────────────────────────────────────────
    {"id": 13, "type": "single-hop",
     "question": "OpenAI được thành lập năm nào?",
     "key":      "2015."},
    {"id": 14, "type": "single-hop",
     "question": "Microsoft mua lại GitHub với giá bao nhiêu?",
     "key":      "7.5 tỷ đô la (2018)."},
    {"id": 15, "type": "single-hop",
     "question": "CEO hiện tại của Apple là ai?",
     "key":      "Tim Cook."},
    {"id": 16, "type": "single-hop",
     "question": "DeepMind được thành lập bởi ai?",
     "key":      "Demis Hassabis, Shane Legg, Mustafa Suleyman."},
    {"id": 17, "type": "single-hop",
     "question": "Anthropic phát triển AI assistant nào?",
     "key":      "Claude."},
    # ── Aggregation ───────────────────────────────────────────────────────────
    {"id": 18, "type": "aggregation",
     "question": "Liệt kê tất cả công ty đầu tư vào Anthropic và số tiền đầu tư?",
     "key":      "Amazon 4 tỷ; Google 300 triệu."},
    {"id": 19, "type": "single-hop",
     "question": "Sam Altman từng làm việc ở đâu trước khi là CEO của OpenAI?",
     "key":      "Y Combinator (Chủ tịch 2014-2019)."},
    {"id": 20, "type": "multi-hop",
     "question": "Người sáng lập OpenAI nào đã rời đi và thành lập công ty AI riêng?",
     "key":      "Elon Musk (xAI); Dario & Daniela Amodei (Anthropic)."},
]


def score_answer(question: str, answer: str, expected_key: str) -> int:
    """LLM-as-Judge: cho điểm 1-5 tự động."""
    raw = _call_openai(
        f"Câu hỏi: {question}\n"
        f"Đáp án chuẩn (từ khóa): {expected_key}\n"
        f"Câu trả lời cần đánh giá: {answer}\n\n"
        f"Cho điểm từ 1-5 (5=hoàn toàn đúng và đầy đủ, 3=đúng một phần, 1=sai hoặc bịa đặt).\n"
        f"Chỉ trả lời một chữ số (1, 2, 3, 4, hoặc 5), không có văn bản khác.",
        max_tokens=10,
    )
    try:
        return int(re.search(r"[1-5]", raw).group())
    except Exception:
        return 3


def run_benchmark(corpus: list, G: nx.DiGraph, tfidf_index: list,
                  questions: list, verbose: bool = True) -> pd.DataFrame:
    """Chạy benchmark và trả về DataFrame so sánh."""
    results = []

    for q in questions:
        qid   = q["id"]
        text  = q["question"]
        qkey  = q["key"]
        qtype = q["type"]

        if verbose:
            print(f"\n[Q{qid:02d}] ({qtype}) {text}")

        flat_ans   = flat_rag_query(text, corpus, tfidf_index)
        flat_score = score_answer(text, flat_ans, qkey)

        graph_ans   = graph_rag_query(text, G, corpus)
        graph_score = score_answer(text, graph_ans, qkey)

        if verbose:
            print(f"       Flat  ({flat_score}/5): {flat_ans[:80]}...")
            print(f"       Graph ({graph_score}/5): {graph_ans[:80]}...")

        results.append({
            "ID":           qid,
            "Type":         qtype,
            "Question":     text,
            "Flat Answer":  flat_ans,
            "Flat Score":   flat_score,
            "Graph Answer": graph_ans,
            "Graph Score":  graph_score,
            "Delta":        graph_score - flat_score,
            "Expected Key": qkey,
        })

    return pd.DataFrame(results)


# =============================================================================
# PHẦN 9: PHÂN TÍCH CHI PHÍ VÀ THỜI GIAN
# =============================================================================

# %% Cell 9 - Cost Analysis

def print_cost_analysis():
    # Giá gpt-4o-mini: input $0.15/1M, output $0.60/1M tokens
    pricing = {"input": 0.15 / 1_000_000, "output": 0.60 / 1_000_000}
    cost = (total_tokens["input"]  * pricing["input"] +
            total_tokens["output"] * pricing["output"])

    print("\n" + "=" * 60)
    print("📊 PHÂN TÍCH CHI PHÍ VÀ THỜI GIAN")
    print("=" * 60)
    print(f"  Model                 : {MODEL}")
    print(f"  Token đầu vào (input) : {total_tokens['input']:>10,}")
    print(f"  Token đầu ra (output) : {total_tokens['output']:>10,}")
    print(f"  Chi phí ước tính      : ${cost:>10.4f} USD")
    print()
    print(f"  Thời gian Indexing    : {total_time['extraction']:>8.1f} s")
    print(f"  Thời gian Flat RAG    : {total_time['flat_rag']:>8.1f} s")
    print(f"  Thời gian Graph RAG   : {total_time['graph_rag']:>8.1f} s")
    total = sum(total_time.values())
    print(f"  Tổng                  : {total:>8.1f} s  ({total/60:.1f} phút)")
    print("=" * 60)


def print_benchmark_summary(df: pd.DataFrame):
    print("\n" + "=" * 60)
    print("🏆 TÓM TẮT BENCHMARK (20 CÂU HỎI)")
    print("=" * 60)
    by_type = df.groupby("Type")[["Flat Score", "Graph Score"]].mean()
    print("\nTrung bình theo loại câu hỏi:")
    print(by_type.to_string())
    print(f"\nTổng thể:")
    print(f"  Flat RAG  trung bình : {df['Flat Score'].mean():.2f}/5")
    print(f"  Graph RAG trung bình : {df['Graph Score'].mean():.2f}/5")
    print(f"  GraphRAG thắng Flat  : {(df['Delta'] > 0).sum()}/{len(df)} câu")
    print(f"  GraphRAG thua Flat   : {(df['Delta'] < 0).sum()}/{len(df)} câu")
    print(f"  Hòa                  : {(df['Delta'] == 0).sum()}/{len(df)} câu")

    hallucination_cases = df[(df["Flat Score"] <= 2) & (df["Graph Score"] >= 4)]
    if not hallucination_cases.empty:
        print(f"\n⚠️  Flat RAG ảo giác nhưng GraphRAG đúng ({len(hallucination_cases)} trường hợp):")
        for _, row in hallucination_cases.iterrows():
            print(f"  Q{row['ID']:02d}: {row['Question'][:70]}")


def save_comparison_table(df: pd.DataFrame, path: str = "benchmark_results.csv"):
    df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"✓ Bảng so sánh đã lưu: {path}")


def plot_benchmark(df: pd.DataFrame, save_path: str = "benchmark_comparison.png"):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    ax = axes[0]
    x  = df["ID"].tolist()
    ax.bar([i - 0.2 for i in x], df["Flat Score"],  width=0.4,
           label="Flat RAG",  color="#4ECDC4", alpha=0.85)
    ax.bar([i + 0.2 for i in x], df["Graph Score"], width=0.4,
           label="Graph RAG", color="#FF6B6B", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xlabel("Câu hỏi ID", fontsize=11)
    ax.set_ylabel("Điểm (1–5)", fontsize=11)
    ax.set_ylim(0, 5.5)
    ax.set_title("So sánh điểm từng câu hỏi", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.axhline(y=3, color="grey", linestyle="--", alpha=0.5)

    ax2     = axes[1]
    by_type = df.groupby("Type")[["Flat Score", "Graph Score"]].mean().reset_index()
    types   = by_type["Type"].tolist()
    x2      = range(len(types))
    ax2.bar([i - 0.2 for i in x2], by_type["Flat Score"],  width=0.4,
            label="Flat RAG",  color="#4ECDC4", alpha=0.85)
    ax2.bar([i + 0.2 for i in x2], by_type["Graph Score"], width=0.4,
            label="Graph RAG", color="#FF6B6B", alpha=0.85)
    ax2.set_xticks(list(x2))
    ax2.set_xticklabels(types, fontsize=10)
    ax2.set_ylabel("Điểm trung bình (1–5)", fontsize=11)
    ax2.set_ylim(0, 5.5)
    ax2.set_title("Trung bình theo loại câu hỏi", fontsize=13, fontweight="bold")
    ax2.legend(fontsize=10)

    plt.suptitle("GraphRAG vs Flat RAG – Benchmark Evaluation",
                 fontsize=15, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✓ Biểu đồ đã lưu: {save_path}")


# =============================================================================
# MAIN PIPELINE
# =============================================================================

# %% Cell 10 - Run Pipeline

def main():
    print("=" * 60)
    print(" LAB DAY 19: GraphRAG – Tech Company Corpus")
    print(f" Thời gian bắt đầu: {datetime.now():%Y-%m-%d %H:%M:%S}")
    print(f" Model: {MODEL}")
    print("=" * 60)

    # Bước 1: Indexing
    print("\n[BƯỚC 1] Entity/Relation Extraction...")
    extracted = run_indexing(TECH_CORPUS, verbose=True)
    with open("extracted_triples.json", "w", encoding="utf-8") as f:
        json.dump(extracted, f, ensure_ascii=False, indent=2)
    print("✓ Triples đã lưu: extracted_triples.json")

    # Bước 2: Graph Construction
    print("\n[BƯỚC 2] Xây dựng đồ thị tri thức (NetworkX)...")
    G = build_knowledge_graph(extracted)
    print_graph_stats(G)

    # Bước 3: Visualization
    print("\n[BƯỚC 3] Trực quan hóa đồ thị...")
    visualize_graph(G, save_path="knowledge_graph.png")

    # Bước 4: Flat RAG index
    print("\n[BƯỚC 4] Xây dựng chỉ mục TF-IDF cho Flat RAG...")
    tfidf_index = build_tfidf_index(TECH_CORPUS)
    print("✓ TF-IDF index hoàn tất.")

    # Bước 5: Benchmark
    print("\n[BƯỚC 5] Chạy 20 câu hỏi benchmark (Flat RAG vs GraphRAG)...")
    df = run_benchmark(TECH_CORPUS, G, tfidf_index, BENCHMARK, verbose=True)

    # Bước 6: Kết quả
    print_benchmark_summary(df)
    save_comparison_table(df, "benchmark_results.csv")
    plot_benchmark(df, "benchmark_comparison.png")

    # Bước 7: Chi phí
    print_cost_analysis()

    print(f"\n[{datetime.now():%H:%M:%S}] Pipeline hoàn tất!")
    return G, df


if __name__ == "__main__":
    G, df = main()
