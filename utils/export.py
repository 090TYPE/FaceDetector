import io
from datetime import datetime


def export_to_excel(records):
    """Return BytesIO with .xlsx file of face log records."""
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment

    wb = Workbook()
    ws = wb.active
    ws.title = 'История распознаваний'

    headers = ['#', 'Дата', 'Время', 'Возраст', 'Пол', 'Эмоция', 'Маска', 'Источник']
    header_fill = PatternFill('solid', fgColor='4F46E5')
    header_font = Font(bold=True, color='FFFFFF')

    for col, h in enumerate(headers, 1):
        cell = ws.cell(row=1, column=col, value=h)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal='center')

    ws.column_dimensions['A'].width = 6
    ws.column_dimensions['B'].width = 14
    ws.column_dimensions['C'].width = 12
    ws.column_dimensions['D'].width = 10
    ws.column_dimensions['E'].width = 12
    ws.column_dimensions['F'].width = 12
    ws.column_dimensions['G'].width = 10
    ws.column_dimensions['H'].width = 12

    for row, rec in enumerate(records, 2):
        ws.cell(row=row, column=1, value=rec.id)
        ws.cell(row=row, column=2, value=rec.timestamp.strftime('%d.%m.%Y'))
        ws.cell(row=row, column=3, value=rec.timestamp.strftime('%H:%M:%S'))
        ws.cell(row=row, column=4, value=rec.age)
        ws.cell(row=row, column=5, value=rec.gender)
        ws.cell(row=row, column=6, value=rec.emotion)
        ws.cell(row=row, column=7, value='Да' if rec.mask else 'Нет')
        ws.cell(row=row, column=8, value=rec.source)

    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)
    return buf


def export_to_pdf(records):
    """Return BytesIO with .pdf report of face log records."""
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer
    from reportlab.lib.units import cm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    import os

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=landscape(A4), leftMargin=1*cm, rightMargin=1*cm)

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle('Title', parent=styles['Title'], fontSize=18, spaceAfter=12)

    story = [
        Paragraph('FaceDetector — История распознаваний', title_style),
        Paragraph(f'Отчёт сформирован: {datetime.now().strftime("%d.%m.%Y %H:%M")}', styles['Normal']),
        Spacer(1, 0.5*cm),
    ]

    data = [['#', 'Дата', 'Время', 'Возраст', 'Пол', 'Эмоция', 'Маска', 'Источник']]
    for rec in records:
        data.append([
            str(rec.id),
            rec.timestamp.strftime('%d.%m.%Y'),
            rec.timestamp.strftime('%H:%M:%S'),
            str(rec.age or '—'),
            rec.gender or '—',
            rec.emotion or '—',
            'Да' if rec.mask else 'Нет',
            rec.source or '—',
        ])

    table = Table(data, repeatRows=1)
    table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#4F46E5')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 11),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#F3F4F6')]),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#E5E7EB')),
        ('FONTSIZE', (0, 1), (-1, -1), 9),
        ('TOPPADDING', (0, 0), (-1, -1), 6),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
    ]))

    story.append(table)
    doc.build(story)
    buf.seek(0)
    return buf
