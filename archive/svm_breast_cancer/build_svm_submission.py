"""Tạo báo cáo Word nộp bài từ kết quả thực nghiệm SVM đã lưu."""

import json
from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[2]
RESULT = ROOT / "reports" / "metrics" / "svm_breast_cancer.json"
DOCX = Path(__file__).with_name("BAO_CAO_THUC_HANH_SVM_BREAST_CANCER.docx")
FIGURES = ROOT / "reports" / "figures"


def shade(cell, fill):
    props = cell._tc.get_or_add_tcPr()
    element = OxmlElement("w:shd")
    element.set(qn("w:fill"), fill)
    props.append(element)


def set_cell(cell, text, bold=False, color=None):
    cell.text = ""
    paragraph = cell.paragraphs[0]
    paragraph.paragraph_format.space_after = Pt(0)
    run = paragraph.add_run(str(text))
    run.bold = bold
    run.font.name = "Times New Roman"
    run.font.size = Pt(10)
    if color:
        run.font.color.rgb = RGBColor(*color)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def table(doc, headers, rows, widths=None):
    result = doc.add_table(rows=1, cols=len(headers))
    result.alignment = WD_TABLE_ALIGNMENT.CENTER
    result.style = "Table Grid"
    result.autofit = False
    for i, value in enumerate(headers):
        set_cell(result.rows[0].cells[i], value, True, (255, 255, 255))
        shade(result.rows[0].cells[i], "1F4E78")
    tr_pr = result.rows[0]._tr.get_or_add_trPr()
    repeat = OxmlElement("w:tblHeader")
    repeat.set(qn("w:val"), "true")
    tr_pr.append(repeat)
    for row_index, row in enumerate(rows):
        cells = result.add_row().cells
        for i, value in enumerate(row):
            set_cell(cells[i], value)
            if row_index % 2 == 1:
                shade(cells[i], "EAF1F8")
    if widths:
        for row in result.rows:
            for cell, width in zip(row.cells, widths):
                cell.width = Inches(width)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)
    return result


def keep_with_next(paragraph):
    paragraph.paragraph_format.keep_with_next = True


def add_page_number(paragraph):
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run("Trang ")
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    paragraph._p.append(field)


def main():
    result = json.loads(RESULT.read_text(encoding="utf-8"))
    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(0.75)
    section.bottom_margin = Inches(0.55)
    section.left_margin = Inches(0.85)
    section.right_margin = Inches(0.85)

    styles = doc.styles
    for style_name in ("Normal", "Title", "Heading 1", "Heading 2", "Caption"):
        style = styles[style_name]
        style.font.name = "Times New Roman"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    normal = styles["Normal"]
    normal.font.size = Pt(11)
    normal.paragraph_format.line_spacing = 1.08
    normal.paragraph_format.space_after = Pt(5)
    styles["Title"].font.size = Pt(19)
    styles["Title"].font.bold = True
    styles["Title"].font.color.rgb = RGBColor(31, 78, 121)
    for border in styles["Title"].element.xpath("./w:pPr/w:pBdr/w:bottom"):
        border.set(qn("w:val"), "nil")
    styles["Heading 1"].font.size = Pt(15)
    styles["Heading 1"].font.bold = True
    styles["Heading 1"].font.color.rgb = RGBColor(31, 78, 121)
    styles["Heading 1"].paragraph_format.space_before = Pt(9)
    styles["Heading 1"].paragraph_format.space_after = Pt(5)

    footer = section.footer.paragraphs[0]
    add_page_number(footer)
    for run in footer.runs:
        run.font.name = "Times New Roman"
        run.font.size = Pt(9)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("BÁO CÁO THỰC HÀNH HỌC MÁY")
    r.bold = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(13)
    r.font.color.rgb = RGBColor(89, 89, 89)

    title = doc.add_paragraph(style="Title")
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.add_run("PHÂN LOẠI UNG THƯ VÚ\nBẰNG LINEAR SVM")
    title.paragraph_format.space_after = Pt(8)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("Bộ dữ liệu Breast Cancer Wisconsin (Diagnostic)")
    run.italic = True
    run.font.size = Pt(12)

    table(doc, ["Thông tin", "Nội dung"], [
        ("Học phần", "Học máy (MAL332)"),
        ("Sinh viên", "........................................................................"),
        ("Mã sinh viên", "........................................................................"),
        ("Lớp", "........................................................................"),
        ("Giảng viên", "........................................................................"),
    ], widths=[1.3, 5.4])

    doc.add_heading("Tóm tắt", level=1)
    doc.add_paragraph(
        "Báo cáo xây dựng bộ phân loại nhị phân bằng Linear Support Vector Machine (LinearSVC) "
        "để nhận diện mẫu u vú lành tính và ác tính. Dữ liệu gồm 569 mẫu với 30 đặc trưng số. "
        "Các đặc trưng được chuẩn hóa bằng StandardScaler. Bốn giá trị C được so sánh; C=0,1 "
        "được chọn theo ROC-AUC trên Validation. Mô hình cuối đạt Accuracy 96,49% và ROC-AUC "
        "0,99438 trên tập Test gồm 114 mẫu."
    )

    doc.add_heading("1. Mục tiêu và dữ liệu", level=1)
    doc.add_paragraph(
        "Mục tiêu là thực hiện đầy đủ quy trình SVM tuyến tính: chuẩn hóa dữ liệu, thử các giá trị "
        "C, so sánh độ rộng biên, chọn mô hình bằng Validation, đánh giá mô hình đã chốt trên Test, "
        "và giải thích 10 đặc trưng có |w| lớn nhất. Bộ dữ liệu Breast Cancer Wisconsin (Diagnostic) "
        "có 569 mẫu, 30 đặc trưng và hai lớp: ác tính (malignant) và lành tính (benign) [1]."
    )
    doc.add_paragraph(
        "Trong thí nghiệm này, lớp ác tính được mã hóa là lớp dương để tính ROC-AUC. Scikit-learn "
        "mã hóa ban đầu ác tính là 0 và lành tính là 1; báo cáo đổi nhãn thành 1 cho ác tính và 0 "
        "cho lành tính nhằm làm rõ cách diễn giải kết quả."
    )

    doc.add_heading("2. Phương pháp", level=1)
    doc.add_paragraph(
        "Dữ liệu được chia phân tầng theo tỷ lệ xấp xỉ 64% Train, 16% Validation và 20% Test, "
        "với seed 42. Như vậy Train+Validation chiếm 80% dữ liệu, còn Test được giữ riêng. "
        "Validation chỉ dùng để chọn C; không sử dụng Test trong quá trình lựa chọn."
    )
    table(doc, ["Tập dữ liệu", "Số mẫu", "Tỷ lệ"], [
        ("Train", result["split_counts"]["train"], "64,0%"),
        ("Validation", result["split_counts"]["validation"], "16,0%"),
        ("Test", result["split_counts"]["test"], "20,0%"),
        ("Tổng", sum(result["split_counts"].values()), "100%"),
    ], widths=[2.2, 2.2, 2.2])

    doc.add_paragraph(
        "Pipeline gồm StandardScaler và LinearSVC. StandardScaler được fit trên Train ở mỗi lượt "
        "thử để tránh rò rỉ dữ liệu; khi đã chọn C, pipeline cuối được fit lại trên Train+Validation. "
        "Mô hình đã chọn được lưu checkpoint trước khi tính các chỉ số trên Test."
    )
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run("f(x) = wᵀx + b;   biên hình học (một phía) = 1 / ‖w‖₂").bold = True
    doc.add_paragraph(
        "Thử C ∈ {0,01; 0,1; 1; 10}. Chọn theo ROC-AUC Validation cao nhất; nếu hòa thì chọn "
        "Accuracy cao hơn, sau đó ưu tiên C nhỏ hơn. C điều khiển mức phạt lỗi phân loại: C nhỏ "
        "tạo điều kiện cho biên rộng hơn, trong khi C lớn phạt lỗi mạnh hơn. Đại lượng 1/‖w‖₂ "
        "được dùng theo yêu cầu đề bài để so sánh độ rộng biên của các bộ phân loại tuyến tính."
    )

    doc.add_heading("3. Kết quả chọn siêu tham số", level=1)
    candidate_rows = []
    margins = {row["C"]: row["margin_1_over_norm_w"] for row in result["margins"]}
    for row in result["candidates"]:
        candidate_rows.append((
            f"{row['C']:g}", f"{margins[row['C']]:.4f}",
            f"{row['validation_accuracy'] * 100:.2f}%",
            f"{row['validation_roc_auc']:.5f}",
        ))
    table(doc, ["C", "1/‖w‖₂", "Accuracy Val", "ROC-AUC Val"], candidate_rows,
          widths=[1.1, 1.5, 1.7, 1.8])
    doc.add_paragraph(
        "C=0,1 và C=10 cùng có ROC-AUC Validation 0,99484. Quy tắc hòa chọn Accuracy "
        "Validation cao hơn nên C=0,1 được chọn (96,70%, so với 93,41%). Margin giảm từ "
        "1,7335 ở C=0,01 xuống 0,1237 ở C=10. Trên các lượt chạy này, điều đó cho thấy véc-tơ "
        "trọng số có chuẩn lớn hơn khi C tăng, tương ứng biên 1/‖w‖₂ hẹp hơn."
    )

    doc.add_heading("4. Đánh giá trên tập Test", level=1)
    doc.add_paragraph(
        f"Sau khi khóa C={result['selected_C']:g}, mô hình cuối được fit trên {result['split_counts']['train'] + result['split_counts']['validation']} mẫu Train+Validation. "
        f"Trên Test, Accuracy đạt {result['test']['accuracy'] * 100:.2f}% và ROC-AUC đạt {result['test']['roc_auc']:.5f}. "
        "ROC-AUC đo khả năng xếp hạng mẫu ác tính cao hơn mẫu lành tính trên nhiều ngưỡng; "
        "Accuracy là tỷ lệ dự đoán đúng tại ngưỡng phân loại mặc định của LinearSVC."
    )
    matrix = result["test"]["confusion_matrix"]
    table(doc, ["Thực tế / Dự đoán", "Lành tính", "Ác tính"], [
        ("Lành tính", matrix[0][0], matrix[0][1]),
        ("Ác tính", matrix[1][0], matrix[1][1]),
    ], widths=[2.4, 2.0, 2.0])
    doc.add_paragraph(
        "Mô hình phân loại đúng 71/72 mẫu lành tính và 39/42 mẫu ác tính. Có 1 mẫu lành tính "
        "bị dự đoán thành ác tính (dương tính giả) và 3 mẫu ác tính bị dự đoán thành lành tính "
        "(âm tính giả). Với bài toán y tế, âm tính giả cần được chú ý vì mô hình bỏ sót mẫu ác tính."
    )
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(FIGURES / "svm_breast_cancer_test.png"), width=Inches(6.3))
    caption = doc.add_paragraph("Hình 1. Ma trận nhầm lẫn và đường ROC của mô hình trên tập Test.")
    caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption.paragraph_format.keep_together = True
    for run in caption.runs:
        run.italic = True
        run.font.size = Pt(9)

    heading = doc.add_heading("5. Mười đặc trưng có |w| lớn nhất", level=1)
    heading.paragraph_format.page_break_before = True
    doc.add_paragraph(
        "Bảng xếp hạng dùng trị tuyệt đối của hệ số w trong không gian đặc trưng đã chuẩn hóa. "
        "|w| lớn biểu thị đóng góp tuyến tính lớn hơn vào điểm quyết định trong mô hình này. Dấu "
        "dương đẩy điểm quyết định về lớp ác tính; dấu âm đẩy về lớp lành tính. Đây là mức đóng "
        "góp của mô hình, không chứng minh quan hệ nhân quả hoặc ý nghĩa lâm sàng độc lập."
    )
    feature_rows = []
    for index, item in enumerate(result["top10_features_by_abs_w"], start=1):
        feature_rows.append((str(index), item["feature"], f"{item['w']:+.4f}", f"{item['abs_w']:.4f}"))
    table(doc, ["Hạng", "Đặc trưng", "w", "|w|"], feature_rows,
          widths=[0.6, 3.8, 1.1, 1.1])
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(FIGURES / "svm_breast_cancer_top10.png"), width=Inches(5.2))
    caption = doc.add_paragraph("Hình 2. Trọng số của 10 đặc trưng có |w| lớn nhất.")
    caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for run in caption.runs:
        run.italic = True
        run.font.size = Pt(9)

    doc.add_heading("6. Kết luận", level=1)
    doc.add_paragraph(
        "Với quy trình chuẩn hóa và chọn siêu tham số chỉ bằng Validation, LinearSVC với C=0,1 "
        "đạt Accuracy Test 96,49% và ROC-AUC 0,99438 trên lần chia seed 42. Margin 1/‖w‖₂ giảm "
        "khi C tăng trong bốn cấu hình đã thử. Mô hình còn bỏ sót 3 trong 42 mẫu ác tính của tập "
        "Test, nên không thể xem kết quả này là công cụ chẩn đoán. Thí nghiệm chỉ minh họa quy "
        "trình học máy trên bộ dữ liệu mẫu; đánh giá y tế thực tế cần dữ liệu độc lập lớn hơn, "
        "kiểm định lâm sàng và giám sát chuyên môn."
    )

    doc.add_heading("Tài liệu tham khảo", level=1)
    doc.add_paragraph(
        "[1] Scikit-learn, “load_breast_cancer,” tài liệu bộ dữ liệu Breast Cancer Wisconsin "
        "(Diagnostic), https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html."
    )

    props = doc.core_properties
    props.title = "Báo cáo thực hành Linear SVM trên Breast Cancer Wisconsin"
    props.subject = "Phân loại u vú lành tính và ác tính bằng LinearSVC"
    props.author = ""
    props.keywords = "LinearSVC, SVM, Breast Cancer Wisconsin, Machine Learning"
    doc.save(DOCX)
    print(DOCX)


if __name__ == "__main__":
    main()
