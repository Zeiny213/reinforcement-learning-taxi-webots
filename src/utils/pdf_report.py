import os
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.pdfgen import canvas

class NumberedCanvas(canvas.Canvas):
    """Canvas class to generate 'Page X of Y' page numbers dynamically."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_number(num_pages)
            super().showPage()
        super().save()

    def draw_page_number(self, page_count):
        self.saveState()
        self.setFont("Helvetica", 9)
        self.setFillColor(colors.HexColor("#4A5568"))
        
        # Header (Top of page)
        self.setLineWidth(0.5)
        self.setStrokeColor(colors.HexColor("#E2E8F0"))
        self.line(54, 750, 558, 750)
        self.drawString(54, 755, "Reinforcement Learning Algorithm Comparison — Taxi-v4")
        
        # Footer
        self.line(54, 50, 558, 50)
        page_text = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(558, 38, page_text)
        self.drawString(54, 38, "Antigravity AI Reinforcement Learning Framework")
        self.restoreState()

def generate_pdf_report(metrics: dict, plot_paths: dict, output_filepath: str):
    """
    Generates a beautifully designed, premium PDF report comparing Q-Learning, SARSA, and Monte Carlo.
    metrics: dict of {algo_name: {mean_reward, std_reward, mean_steps, success_rate, total_time_s}}
    plot_paths: dict of {plot_name: path} (keys: 'reward', 'steps', 'time')
    """
    doc = SimpleDocTemplate(
        output_filepath,
        pagesize=letter,
        leftMargin=54,
        rightMargin=54,
        topMargin=72,
        bottomMargin=72
    )
    
    styles = getSampleStyleSheet()
    
    # Custom premium styles
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Heading1'],
        fontName='Helvetica-Bold',
        fontSize=24,
        leading=28,
        textColor=colors.HexColor("#1A365D"),
        spaceAfter=15
    )
    
    subtitle_style = ParagraphStyle(
        'DocSub',
        parent=styles['Normal'],
        fontName='Helvetica-Oblique',
        fontSize=11,
        leading=14,
        textColor=colors.HexColor("#4A5568"),
        spaceAfter=25
    )
    
    h1_style = ParagraphStyle(
        'DocH1',
        parent=styles['Heading2'],
        fontName='Helvetica-Bold',
        fontSize=15,
        leading=18,
        textColor=colors.HexColor("#1A365D"),
        spaceBefore=18,
        spaceAfter=10,
        keepWithNext=True
    )
    
    body_style = ParagraphStyle(
        'DocBody',
        parent=styles['BodyText'],
        fontName='Helvetica',
        fontSize=10.5,
        leading=15,
        textColor=colors.HexColor("#2D3748"),
        spaceAfter=10
    )
    
    table_header_style = ParagraphStyle(
        'TableHeader',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=9.5,
        leading=12,
        textColor=colors.white,
        alignment=1 # Center
    )
    
    table_cell_style = ParagraphStyle(
        'TableCell',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9.5,
        leading=12,
        textColor=colors.HexColor("#2D3748"),
        alignment=1 # Center
    )
    
    table_cell_bold_style = ParagraphStyle(
        'TableCellBold',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=9.5,
        leading=12,
        textColor=colors.HexColor("#1A365D"),
        alignment=1 # Center
    )

    story = []
    
    # Title & Subtitle Banner
    story.append(Paragraph("Reinforcement Learning Performance Comparison", title_style))
    story.append(Paragraph("A Comparative Evaluation of Q-Learning, SARSA, and First-Visit Monte Carlo on Gymnasium Taxi-v4", subtitle_style))
    
    # Executive Summary Section
    story.append(Paragraph("1. Executive Summary", h1_style))
    exec_summary_text = (
        "This report provides an in-depth empirical comparison of three foundational tabular reinforcement learning "
        "algorithms implemented from scratch: <b>Q-Learning</b> (off-policy TD), <b>SARSA</b> (on-policy TD), and "
        "<b>First-Visit Monte Carlo</b> (MC, return-based updates). Each agent was trained on the standardized "
        "Gymnasium <b>Taxi-v4</b> environment under identical seeds to guarantee full experimental reproducibility. "
        "The algorithms are benchmarked on three key parameters: sample convergence rate (reward growth), policy "
        "optimality (average evaluation steps to goal), and wall-clock training efficiency (time to reach optimal policy)."
    )
    story.append(Paragraph(exec_summary_text, body_style))
    story.append(Spacer(1, 10))
    
    # Empirical Metrics Table
    story.append(Paragraph("2. Quantitative Benchmark Metrics", h1_style))
    
    # Constructing data matrix
    table_data = [
        [
            Paragraph("Algorithm", table_header_style),
            Paragraph("Success Rate (%)", table_header_style),
            Paragraph("Mean Steps to Goal", table_header_style),
            Paragraph("Mean Eval Reward", table_header_style),
            Paragraph("Training Time (s)", table_header_style)
        ]
    ]
    
    for algo_name, data in metrics.items():
        table_data.append([
            Paragraph(f"<b>{algo_name}</b>", table_cell_bold_style),
            Paragraph(f"{data['success_rate']:.1f}%", table_cell_style),
            Paragraph(f"{data['mean_steps']:.2f}", table_cell_style),
            Paragraph(f"{data['mean_reward']:.2f} ± {data['std_reward']:.1f}", table_cell_style),
            Paragraph(f"{data['total_time_s']:.2f}s", table_cell_style)
        ])
        
    metrics_table = Table(table_data, colWidths=[1.5*inch, 1.25*inch, 1.5*inch, 1.5*inch, 1.25*inch])
    metrics_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#1A365D")),
        ('ALIGN', (0,0), (-1,-1), 'CENTER'),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('BOTTOMPADDING', (0,0), (-1,0), 8),
        ('TOPPADDING', (0,0), (-1,0), 8),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#E2E8F0")),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor("#F7FAFC")]),
        ('BOTTOMPADDING', (0,1), (-1,-1), 6),
        ('TOPPADDING', (0,1), (-1,-1), 6),
    ]))
    
    story.append(metrics_table)
    story.append(Spacer(1, 20))
    
    # Convergence Charts Section (Keep together to prevent breaks)
    chart_story = []
    chart_story.append(Paragraph("3. Visual Convergence & Metrics Charts", h1_style))
    
    # Add Reward Convergence Plot
    if 'reward' in plot_paths and os.path.exists(plot_paths['reward']):
        chart_story.append(Paragraph("<b>Figure 1: Reward Convergence Curve (Moving Average over 100 Episodes)</b>", body_style))
        chart_story.append(Image(plot_paths['reward'], width=5.5*inch, height=3.3*inch))
        chart_story.append(Spacer(1, 15))
        
    # Add Steps Plot
    if 'steps' in plot_paths and os.path.exists(plot_paths['steps']):
        chart_story.append(Paragraph("<b>Figure 2: Average Steps per Episode to Complete Passenger Pick-and-Drop</b>", body_style))
        chart_story.append(Image(plot_paths['steps'], width=5.5*inch, height=3.3*inch))
        chart_story.append(Spacer(1, 15))
        
    # Add Training Time Plot
    if 'time' in plot_paths and os.path.exists(plot_paths['time']):
        chart_story.append(Paragraph("<b>Figure 3: Training Wall-Clock Time Comparison (seconds)</b>", body_style))
        chart_story.append(Image(plot_paths['time'], width=4.5*inch, height=2.8*inch))
        chart_story.append(Spacer(1, 20))
        
    story.append(KeepTogether(chart_story))
    
    # Analysis & Algorithm Differences
    discussion_story = []
    discussion_story.append(Paragraph("4. Algorithmic Differences & Behavior Analysis", h1_style))
    
    discussion_text_1 = (
        "<b>Q-Learning (Off-Policy Temporal Difference):</b> Q-learning learns the optimal policy directly by updating "
        "value estimates based on the greedy action selection (using the max operator) rather than the actual exploratory "
        "action taken by the agent. This allows it to explore aggressively while learning a highly optimal path. In Taxi-v4, "
        "this causes Q-learning to converge rapidly to the absolute shortest route, disregarding exploration risk "
        "in its value updates."
    )
    discussion_story.append(Paragraph(discussion_text_1, body_style))
    
    discussion_text_2 = (
        "<b>SARSA (On-Policy Temporal Difference):</b> SARSA updates its action values based on the action actually selected "
        "by its exploration policy (including random exploratory steps). Since it accounts for the potential penalty of "
        "random actions, it learns a more cautious policy. In deterministic navigation tasks, SARSA is robust but takes "
        "slightly more episodes to stabilize compared to Q-learning when exploration is high, as it factors in random failures."
    )
    discussion_story.append(Paragraph(discussion_text_2, body_style))
    
    discussion_text_3 = (
        "<b>First-Visit Monte Carlo:</b> Unlike TD methods (Q-Learning and SARSA) which use bootstrapping (updates based on "
        "neighboring value estimates), Monte Carlo only updates values after completing entire episodes. It relies on actual "
        "discounted returns (G). Because it must complete an entire trajectory to perform a single update, its learning is "
        "slower, highly sensitive to episode length, and requires significantly more training episodes in larger state spaces "
        "to achieve full convergence."
    )
    discussion_story.append(Paragraph(discussion_text_3, body_style))
    
    story.append(KeepTogether(discussion_story))
    
    # Build Document
    doc.build(story, canvasmaker=NumberedCanvas)
