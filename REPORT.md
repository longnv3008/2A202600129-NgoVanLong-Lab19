# BÁO CÁO BÀI TẬP LAB DAY 19: XÂY DỰNG HỆ THỐNG GRAPHRAG VỚI TECH COMPANY CORPUS

**Sinh viên:** Ngô Văn Long  
**Mã học viên:** 2A202600129

## 1. Kết quả thực hiện
- **Mã nguồn:** Quá trình xây dựng, trích xuất và đánh giá hệ thống GraphRAG được hoàn thiện đầy đủ trong file `graphrag_lab_day19.py` và `graphrag_lab_day19.ipynb`.
- **Trực quan hóa đồ thị:** Đồ thị tri thức (Knowledge Graph) đã được xây dựng thành công từ tập dữ liệu. Hình ảnh trực quan của đồ thị được lưu tại file `knowledge_graph.png`.

## 2. So sánh và Đánh giá Flat RAG vs GraphRAG
Đã tiến hành chạy benchmark trên bộ 20 câu hỏi bao gồm cả truy vấn đơn bước (single-hop) và đa bước (multi-hop).
- Biểu đồ đánh giá tổng quan được lưu tại: `benchmark_comparison.png`.
- Dữ liệu đánh giá chi tiết lưu tại: `benchmark_results.csv`.

### Trường hợp điển hình: Flat RAG bị ảo giác (Hallucination) nhưng GraphRAG trả lời đúng
Qua quá trình so sánh, với những câu hỏi phức tạp yêu cầu kết nối chuỗi sự kiện, Flat RAG thường cung cấp thông tin sai lệch hoặc bị lạc đề (ảo giác), trong khi GraphRAG xử lý rất tốt nhờ khả năng duyệt đồ thị (graph traversal).

**Ví dụ (Câu hỏi Benchmark ID 11):**
* **Câu hỏi:** *"Công ty sở hữu DeepMind và đầu tư vào Anthropic, CEO là ai?"*
* **Câu trả lời của Flat RAG (Score: 2):** 
  > *"Công ty sở hữu DeepMind là Google. Google đã đầu tư vào Anthropic. CEO của Microsoft AI là Mustafa Suleyman, người đã rời DeepMind và gia nhập Microsoft."*
  => **Lỗi ảo giác:** Nhận diện sai trọng tâm câu hỏi. RAG tìm được dữ liệu liên quan nhưng lại nhặt nhầm thông tin "CEO của Microsoft AI" thay vì tìm CEO của chính công ty (Google).
* **Câu trả lời của GraphRAG (Score: 5):** 
  > *"Tóm lại, công ty sở hữu DeepMind và đầu tư vào Anthropic là Google, và CEO của Google là Sundar Pichai."*
  => **Chính xác:** Nhờ thông tin được cấu trúc thành các triples, GraphRAG lần theo chính xác chuỗi quan hệ: `(DeepMind) --[ACQUIRED_BY]--> (Google)`, `(Google) --[INVESTED_IN]--> (Anthropic)`, và `(Sundar Pichai) --[CEO_OF]--> (Google)`.

## 3. Phân tích chi phí và thời gian xây dựng đồ thị
*(Số liệu dưới đây được trích xuất từ log chạy script thực tế)*

- **Thống kê Token (OpenAI API):**
  - Model: `gpt-4o-mini`
  - Token đầu vào (input): `53,183`
  - Token đầu ra (output): `16,435`
  - Chi phí ước tính: **`$0.0178 USD`**

- **Thời gian thực thi:**
  - Thời gian Indexing (Trích xuất thực thể & xây dựng đồ thị): `208.8 s`
  - Thời gian truy vấn Flat RAG (20 câu): `29.0 s`
  - Thời gian truy vấn Graph RAG (20 câu): `90.0 s`
  - Tổng thời gian: `327.8 s (5.5 phút)`

---
*Ghi chú: Báo cáo này đính kèm cùng file Source code, file CSV benchmark và các ảnh chụp trực quan trong tệp nén đính kèm.*
