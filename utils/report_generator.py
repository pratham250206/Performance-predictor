import datetime

class AcademicReportGenerator:
    """
    Assembles printable HTML academic assessment briefs and Markdown summaries
    for counselors, parents, and administrative reviews.
    """
    def __init__(self):
        pass

    @staticmethod
    def generate_html_report(student_id, features, prediction, probabilities, explanation_list, recommendations):
        """
        Generates a self-contained, print-friendly HTML academic report.
        """
        # Format date
        date_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
        
        # Color coding for prediction
        risk_colors = {
            'High Performer': {'bg': '#d1fae5', 'text': '#065f46', 'border': '#34d399'},
            'Average Performer': {'bg': '#fef3c7', 'text': '#92400e', 'border': '#fbbf24'},
            'At Risk': {'bg': '#fee2e2', 'text': '#991b1b', 'border': '#f87171'}
        }
        
        color = risk_colors.get(prediction, {'bg': '#f3f4f6', 'text': '#1f2937', 'border': '#d1d5db'})
        
        # Create probability breakdown HTML
        prob_html = ""
        classes = ['At Risk', 'Average Performer', 'High Performer']
        for i, cl in enumerate(classes):
            pct = probabilities[i] * 100
            prob_html += f"""
            <div style="margin-bottom: 8px;">
                <span style="font-weight: 500; font-size: 14px;">{cl}:</span>
                <div style="background-color: #e5e7eb; border-radius: 4px; height: 10px; width: 100%; margin-top: 4px; overflow: hidden;">
                    <div style="background-color: {'#ef4444' if i==0 else '#f59e0b' if i==1 else '#10b981'}; width: {pct}%; height: 100%;"></div>
                </div>
                <span style="font-size: 12px; color: #4b5563;">{pct:.1f}% confidence</span>
            </div>
            """

        # Create explanation list HTML
        xai_rows = ""
        if explanation_list:
            for rule, weight in explanation_list:
                sign_text = "Risk Driver" if weight > 0 else "Protective Factor"
                sign_color = "#ef4444" if weight > 0 else "#10b981"
                xai_rows += f"""
                <tr>
                    <td style="padding: 10px; border-bottom: 1px solid #e5e7eb; font-size: 13px; font-family: monospace;">{rule}</td>
                    <td style="padding: 10px; border-bottom: 1px solid #e5e7eb; font-size: 13px; font-weight: bold; color: {sign_color};">{weight:+.4f}</td>
                    <td style="padding: 10px; border-bottom: 1px solid #e5e7eb; font-size: 13px; color: #374151;">{sign_text}</td>
                </tr>
                """
        else:
            xai_rows = "<tr><td colspan='3' style='padding: 10px; text-align: center; color: #6b7280;'>No XAI attributions calculated.</td></tr>"

        # Create interventions list HTML
        intervention_html = ""
        for item in recommendations['interventions']:
            priority_color = "#ef4444" if item['priority'] == 'Critical' else "#f59e0b" if item['priority'] == 'High' else "#3b82f6" if item['priority'] == 'Medium' else "#10b981"
            intervention_html += f"""
            <div style="border-left: 4px solid {priority_color}; background-color: #f9fafb; padding: 12px; margin-bottom: 12px; border-radius: 0 4px 4px 0;">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">
                    <span style="font-weight: bold; font-size: 15px; color: #111827;">{item['title']}</span>
                    <span style="font-size: 11px; padding: 2px 6px; border-radius: 12px; color: white; background-color: {priority_color}; font-weight: bold;">{item['priority']} Priority</span>
                </div>
                <p style="margin: 0 0 8px 0; font-size: 13.5px; line-height: 1.5; color: #374151;">{item['action']}</p>
                <div style="font-size: 12px; color: #6b7280; font-style: italic;">
                    <strong>Execution Timeline:</strong> {item['timeline']}
                </div>
            </div>
            """

        # Build full HTML
        html_content = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>Academic Evaluation Report: Student {student_id}</title>
    <style>
        body {{
            font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif;
            color: #111827;
            line-height: 1.6;
            margin: 0;
            padding: 40px;
            background-color: #ffffff;
        }}
        @media print {{
            body {{
                padding: 0;
            }}
            .no-print {{
                display: none;
            }}
        }}
        .header {{
            border-bottom: 3px solid #1e3a8a;
            padding-bottom: 20px;
            margin-bottom: 30px;
            display: flex;
            justify-content: space-between;
            align-items: flex-end;
        }}
        .header h1 {{
            margin: 0;
            color: #1e3a8a;
            font-size: 26px;
        }}
        .header p {{
            margin: 5px 0 0 0;
            color: #4b5563;
            font-size: 14px;
        }}
        .grid {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 30px;
            margin-bottom: 30px;
        }}
        .card {{
            border: 1px solid #e5e7eb;
            border-radius: 8px;
            padding: 20px;
            background-color: #ffffff;
            box-shadow: 0 1px 3px rgba(0,0,0,0.05);
        }}
        .card h2 {{
            margin-top: 0;
            margin-bottom: 15px;
            font-size: 18px;
            color: #1e3a8a;
            border-bottom: 1px solid #e5e7eb;
            padding-bottom: 8px;
        }}
        .meta-table {{
            width: 100%;
            border-collapse: collapse;
        }}
        .meta-table td {{
            padding: 8px 0;
            border-bottom: 1px dashed #f3f4f6;
            font-size: 13.5px;
        }}
        .meta-table td.label {{
            font-weight: bold;
            color: #4b5563;
            width: 50%;
        }}
        .meta-table td.value {{
            text-align: right;
            color: #111827;
        }}
        .status-badge {{
            display: inline-block;
            padding: 6px 12px;
            border-radius: 6px;
            font-weight: bold;
            font-size: 15px;
            border: 1px solid {color['border']};
            background-color: {color['bg']};
            color: {color['text']};
            margin-top: 10px;
        }}
        .xai-table {{
            width: 100%;
            border-collapse: collapse;
            margin-top: 10px;
        }}
        .xai-table th {{
            background-color: #f3f4f6;
            text-align: left;
            padding: 10px;
            font-size: 13px;
            color: #374151;
            border-bottom: 2px solid #e5e7eb;
        }}
        .footer {{
            margin-top: 50px;
            border-top: 1px solid #e5e7eb;
            padding-top: 20px;
            font-size: 12px;
            color: #6b7280;
            text-align: center;
        }}
        .signature-section {{
            margin-top: 40px;
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 50px;
        }}
        .sig-box {{
            border-top: 1px solid #9ca3af;
            text-align: center;
            padding-top: 8px;
            margin-top: 50px;
            font-size: 13px;
            color: #4b5563;
        }}
    </style>
</head>
<body>
    <div class="no-print" style="margin-bottom: 20px; padding: 10px; background-color: #eff6ff; border: 1px solid #bfdbfe; border-radius: 6px; font-size: 14px;">
        💡 <strong>Print Tip:</strong> Use your browser's Print function (Ctrl+P or Cmd+P) and set the layout to "Save as PDF" to generate an official PDF file.
    </div>

    <div class="header">
        <div>
            <h1>Intelligent Educational Analytics</h1>
            <p>AI-Driven Student Risk Evaluation & Academic Brief</p>
        </div>
        <div style="text-align: right;">
            <p><strong>Report Date:</strong> {date_str}</p>
            <p><strong>Evaluation Engine:</strong> Hybrid CNN-LSTM + LIME v1.2</p>
        </div>
    </div>

    <div class="grid">
        <!-- Student Information Card -->
        <div class="card">
            <h2>Student Profile</h2>
            <table class="meta-table">
                <tr>
                    <td class="label">Student ID:</td>
                    <td class="value"><strong>STD_{student_id}</strong></td>
                </tr>
                <tr>
                    <td class="label">Gender:</td>
                    <td class="value">{features.get('Gender', 'N/A')}</td>
                </tr>
                <tr>
                    <td class="label">Socioeconomic Status:</td>
                    <td class="value">{features.get('Socioeconomic_Status', 'N/A')}</td>
                </tr>
                <tr>
                    <td class="label">Parental Education:</td>
                    <td class="value">{features.get('Parental_Education', 'N/A')}</td>
                </tr>
                <tr>
                    <td class="label">Attendance Rate:</td>
                    <td class="value">{features.get('Attendance_Rate', 0):.1f}%</td>
                </tr>
                <tr>
                    <td class="label">Study Hours/Week:</td>
                    <td class="value">{features.get('Study_Hours_Per_Week', 0):.1f} hrs</td>
                </tr>
                <tr>
                    <td class="label">LMS Login Frequency:</td>
                    <td class="value">{features.get('LMS_Logins', 0)} logins</td>
                </tr>
            </table>
        </div>

        <!-- Predictive Diagnostics Card -->
        <div class="card">
            <h2>AI Diagnostic Status</h2>
            <div style="font-size: 14px; color: #4b5563;">Predicted Academic Status:</div>
            <div class="status-badge">{prediction}</div>
            
            <div style="margin-top: 20px;">
                <h3 style="margin: 0 0 10px 0; font-size: 15px; color: #1e3a8a;">Classification Probability</h3>
                {prob_html}
            </div>
        </div>
    </div>

    <!-- XAI Local Explanations Card -->
    <div class="card" style="margin-bottom: 30px;">
        <h2>Explainable AI (LIME) Local Interpretation</h2>
        <p style="margin: 0 0 15px 0; font-size: 13.5px; color: #4b5563;">
            The table below documents the top features influencing the neural network's prediction. 
            <strong>Positive weights</strong> pull the prediction towards the predicted class; 
            <strong>negative weights</strong> push it away.
        </p>
        <table class="xai-table">
            <thead>
                <tr>
                    <th>Local Decision Rule</th>
                    <th>Weight</th>
                    <th>Attribution Impact</th>
                </tr>
            </thead>
            <tbody>
                {xai_rows}
            </tbody>
        </table>
    </div>

    <!-- Targeted Interventions Card -->
    <div class="card" style="margin-bottom: 30px;">
        <h2>Pedagogical Intervention Plan</h2>
        <p style="margin: 0 0 15px 0; font-size: 13.5px; color: #4b5563;">
            Based on the local decision drivers identified by LIME, the system has constructed the following targeted recommendations:
        </p>
        {intervention_html}
    </div>

    <!-- Counselor Signature Block -->
    <div class="signature-section">
        <div class="sig-box">
            Academic Advisor / Counselor Signature
        </div>
        <div class="sig-box">
            Institution Review Authority / Date
        </div>
    </div>

    <div class="footer">
        <p>CONFIDENTIAL — Educational Institution Academic Intervention Brief. Generated by AI Student Performance Platform.</p>
        <p>© 2026 Student Performance Predictor. All rights reserved.</p>
    </div>
</body>
</html>
"""
        return html_content

    @staticmethod
    def generate_markdown_report(student_id, features, prediction, probabilities, recommendations):
        """
        Generates a summary markdown report suitable for copy-pasting into text logs.
        """
        prob_str = f"At Risk: {probabilities[0]*100:.1f}%, Average: {probabilities[1]*100:.1f}%, High: {probabilities[2]*100:.1f}%"
        
        md = f"""# Academic Evaluation Report: Student {student_id}
**Report Date:** {datetime.datetime.now().strftime("%Y-%m-%d")}
**Engine:** Hybrid CNN-LSTM (Tabular + Temporal Sequence)

## 1. Student Summary Profile
- **Student ID:** STD_{student_id}
- **Gender:** {features.get('Gender', 'N/A')}
- **Socioeconomic Status:** {features.get('Socioeconomic_Status', 'N/A')}
- **Attendance Rate:** {features.get('Attendance_Rate', 0):.1f}%
- **Weekly Study Hours:** {features.get('Study_Hours_Per_Week', 0):.1f}
- **Total LMS Logins:** {features.get('LMS_Logins', 0)}
- **Quiz Average:** {features.get('Quiz_Average', 0):.1f}/100

## 2. Artificial Intelligence Diagnostics
- **Predicted Performance Level:** **{prediction}**
- **Probability Breakdown:** {prob_str}
- **Composite Risk Index:** {features.get('Risk_Indication_Index', 0.0)*100:.1f}%

## 3. Targeted Interventions
The following steps are recommended based on the student's risk profile:
"""
        for i, item in enumerate(recommendations['interventions']):
            md += f"\n### Intervention {i+1}: {item['title']}\n"
            md += f"- **Priority:** {item['priority']}\n"
            md += f"- **Timeline:** {item['timeline']}\n"
            md += f"- **Action Plan:** {item['action']}\n"

        md += "\n---\n*CONFIDENTIAL DOCUMENT — Generated by Educational Analytics Platform.*"
        return md
