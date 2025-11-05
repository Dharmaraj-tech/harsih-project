"""
PDF Report Generation Module
Creates downloadable PDF reports for deepfake detection results.
"""

from reportlab.lib.pagesizes import letter, A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, List
from loguru import logger


class DeepfakeDetectionReport:
    """Generate PDF reports for deepfake detection results."""
    
    def __init__(self, output_path: str):
        """
        Initialize report generator.
        
        Args:
            output_path: Path to save PDF report
        """
        self.output_path = output_path
        self.doc = SimpleDocTemplate(
            output_path,
            pagesize=letter,
            rightMargin=72,
            leftMargin=72,
            topMargin=72,
            bottomMargin=18
        )
        self.styles = getSampleStyleSheet()
        self.story = []
        
        # Custom styles
        self.title_style = ParagraphStyle(
            'CustomTitle',
            parent=self.styles['Heading1'],
            fontSize=24,
            textColor=colors.HexColor('#1a1a1a'),
            spaceAfter=30,
            alignment=TA_CENTER,
            fontName='Helvetica-Bold'
        )
        
        self.heading_style = ParagraphStyle(
            'CustomHeading',
            parent=self.styles['Heading2'],
            fontSize=16,
            textColor=colors.HexColor('#333333'),
            spaceAfter=12,
            spaceBefore=12,
            fontName='Helvetica-Bold'
        )
        
        self.body_style = ParagraphStyle(
            'CustomBody',
            parent=self.styles['BodyText'],
            fontSize=11,
            textColor=colors.HexColor('#444444'),
            spaceAfter=10,
            alignment=TA_LEFT
        )
        
        logger.info(f"Report initialized: {output_path}")
    
    def add_title(self, title: str = "Deepfake Detection Report"):
        """Add report title."""
        self.story.append(Paragraph(title, self.title_style))
        self.story.append(Spacer(1, 0.2 * inch))
    
    def add_metadata(self, metadata: Dict[str, str]):
        """
        Add metadata section.
        
        Args:
            metadata: Dictionary of metadata key-value pairs
        """
        self.story.append(Paragraph("Report Information", self.heading_style))
        
        data = [[k, v] for k, v in metadata.items()]
        
        table = Table(data, colWidths=[2.5 * inch, 4 * inch])
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#f0f0f0')),
            ('TEXTCOLOR', (0, 0), (-1, -1), colors.black),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
            ('FONTNAME', (1, 0), (1, -1), 'Helvetica'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
            ('TOPPADDING', (0, 0), (-1, -1), 8),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
        ]))
        
        self.story.append(table)
        self.story.append(Spacer(1, 0.3 * inch))
    
    def add_detection_result(
        self,
        prediction: str,
        confidence: float,
        file_type: str = 'video'
    ):
        """
        Add detection result section.
        
        Args:
            prediction: Prediction label ('Real' or 'Fake')
            confidence: Confidence score (0-1)
            file_type: Type of file analyzed
        """
        self.story.append(Paragraph("Detection Result", self.heading_style))
        
        # Result color
        result_color = colors.green if prediction == 'Real' else colors.red
        
        # Create result table
        data = [
            ["File Type", file_type.capitalize()],
            ["Prediction", prediction],
            ["Confidence", f"{confidence * 100:.2f}%"],
            ["Status", "AUTHENTIC" if prediction == 'Real' else "MANIPULATED"]
        ]
        
        table = Table(data, colWidths=[2.5 * inch, 4 * inch])
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#f0f0f0')),
            ('BACKGROUND', (1, 1), (1, 1), result_color.clone(alpha=0.2)),
            ('TEXTCOLOR', (0, 0), (-1, -1), colors.black),
            ('TEXTCOLOR', (1, 3), (1, 3), result_color),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
            ('FONTNAME', (1, 0), (1, -1), 'Helvetica'),
            ('FONTNAME', (1, 3), (1, 3), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 11),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 10),
            ('TOPPADDING', (0, 0), (-1, -1), 10),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
        ]))
        
        self.story.append(table)
        self.story.append(Spacer(1, 0.3 * inch))
    
    def add_metrics(self, metrics: Dict[str, float]):
        """
        Add model performance metrics.
        
        Args:
            metrics: Dictionary of metric names and values
        """
        self.story.append(Paragraph("Model Performance Metrics", self.heading_style))
        
        data = [["Metric", "Value"]]
        for metric_name, metric_value in metrics.items():
            data.append([metric_name.capitalize(), f"{metric_value:.4f}"])
        
        table = Table(data, colWidths=[3 * inch, 3.5 * inch])
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2c3e50')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 12),
            ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
            ('FONTSIZE', (0, 1), (-1, -1), 10),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
            ('TOPPADDING', (0, 0), (-1, -1), 8),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f9f9f9')]),
        ]))
        
        self.story.append(table)
        self.story.append(Spacer(1, 0.3 * inch))
    
    def add_image(
        self,
        image_path: str,
        caption: str = "",
        width: float = 5 * inch,
        height: Optional[float] = None
    ):
        """
        Add image to report.
        
        Args:
            image_path: Path to image file
            caption: Image caption
            width: Image width
            height: Image height (auto if None)
        """
        if not Path(image_path).exists():
            logger.warning(f"Image not found: {image_path}")
            return
        
        try:
            img = Image(image_path, width=width, height=height)
            self.story.append(img)
            
            if caption:
                caption_style = ParagraphStyle(
                    'Caption',
                    parent=self.styles['Normal'],
                    fontSize=9,
                    textColor=colors.HexColor('#666666'),
                    alignment=TA_CENTER,
                    spaceAfter=12
                )
                self.story.append(Spacer(1, 0.1 * inch))
                self.story.append(Paragraph(caption, caption_style))
            
            self.story.append(Spacer(1, 0.2 * inch))
            
        except Exception as e:
            logger.error(f"Error adding image: {str(e)}")
    
    def add_section(self, title: str, content: str):
        """
        Add custom section.
        
        Args:
            title: Section title
            content: Section content
        """
        self.story.append(Paragraph(title, self.heading_style))
        self.story.append(Paragraph(content, self.body_style))
        self.story.append(Spacer(1, 0.2 * inch))
    
    def add_analysis_details(self, details: List[str]):
        """
        Add analysis details as bullet points.
        
        Args:
            details: List of detail strings
        """
        self.story.append(Paragraph("Analysis Details", self.heading_style))
        
        for detail in details:
            bullet_text = f"• {detail}"
            self.story.append(Paragraph(bullet_text, self.body_style))
        
        self.story.append(Spacer(1, 0.3 * inch))
    
    def add_disclaimer(self):
        """Add disclaimer section."""
        disclaimer_text = """
        <b>Disclaimer:</b> This report is generated by an AI-based deepfake detection system. 
        While the model has been trained on extensive datasets and achieves high accuracy, 
        no automated system is perfect. Results should be considered as supporting evidence 
        and may require human verification for critical applications. The confidence score 
        indicates the model's certainty in its prediction.
        """
        
        disclaimer_style = ParagraphStyle(
            'Disclaimer',
            parent=self.styles['Normal'],
            fontSize=9,
            textColor=colors.HexColor('#666666'),
            alignment=TA_LEFT,
            spaceBefore=20,
            spaceAfter=10,
            borderColor=colors.HexColor('#cccccc'),
            borderWidth=1,
            borderPadding=10,
            backColor=colors.HexColor('#f9f9f9')
        )
        
        self.story.append(Paragraph(disclaimer_text, disclaimer_style))
    
    def build(self):
        """Build and save the PDF report."""
        try:
            self.doc.build(self.story)
            logger.info(f"Report generated successfully: {self.output_path}")
            return True
        except Exception as e:
            logger.error(f"Error generating report: {str(e)}")
            return False


def create_detection_report(
    output_path: str,
    file_name: str,
    file_type: str,
    prediction: str,
    confidence: float,
    visualization_paths: Optional[Dict[str, str]] = None,
    metrics: Optional[Dict[str, float]] = None,
    additional_info: Optional[Dict[str, str]] = None
) -> bool:
    """
    Create a complete detection report.
    
    Args:
        output_path: Path to save PDF
        file_name: Name of analyzed file
        file_type: Type of file ('video' or 'audio')
        prediction: Prediction result
        confidence: Confidence score
        visualization_paths: Dictionary of visualization image paths
        metrics: Model performance metrics
        additional_info: Additional metadata
        
    Returns:
        True if successful
    """
    report = DeepfakeDetectionReport(output_path)
    
    # Title
    report.add_title("Deepfake Detection Analysis Report")
    
    # Metadata
    metadata = {
        "Analysis Date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "File Name": file_name,
        "File Type": file_type.capitalize(),
        "Report Generated By": "AI Deepfake Detection System v1.0"
    }
    
    if additional_info:
        metadata.update(additional_info)
    
    report.add_metadata(metadata)
    
    # Detection Result
    report.add_detection_result(prediction, confidence, file_type)
    
    # Add visualizations
    if visualization_paths:
        if 'confidence' in visualization_paths:
            report.add_image(
                visualization_paths['confidence'],
                caption="Confidence Score Visualization",
                width=4.5 * inch
            )
        
        if 'frames' in visualization_paths:
            report.add_image(
                visualization_paths['frames'],
                caption="Sample Video Frames",
                width=5.5 * inch
            )
        
        if 'spectrogram' in visualization_paths:
            report.add_image(
                visualization_paths['spectrogram'],
                caption="Audio Spectrogram Analysis",
                width=5.5 * inch
            )
    
    # Metrics
    if metrics:
        report.add_metrics(metrics)
    
    # Analysis details
    details = [
        f"The analyzed {file_type} has been classified as {prediction}",
        f"Model confidence level: {confidence * 100:.2f}%",
        f"Detection method: CNN-RNN {'Video' if file_type == 'video' else 'Audio'} Analysis",
        "Advanced AI algorithms analyzed temporal and spatial patterns"
    ]
    report.add_analysis_details(details)
    
    # Disclaimer
    report.add_disclaimer()
    
    # Build report
    return report.build()
