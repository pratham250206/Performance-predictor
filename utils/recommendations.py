class RecommendationEngine:
    """
    Translates LIME/SHAP feature attributions and engineered student metrics
    into concrete, personalized academic intervention strategies.
    """
    def __init__(self):
        pass

    def generate_interventions(self, student_features, explanation_list=None):
        """
        Analyzes student attributes and local explanations to generate structured recommendations.
        
        Args:
            student_features (dict): Raw feature values for the student.
            explanation_list (list): List of (feature_rule, weight) tuples from LIME/SHAP.
        """
        interventions = []
        risk_level = "Green (Low Risk)"
        
        # Determine risk level based on simple rules or prediction (for styling output)
        att = student_features.get('Attendance_Rate', 100)
        quiz = student_features.get('Quiz_Average', 100)
        delay = student_features.get('Assignment_Submission_Delay', 0)
        
        if att < 60 or quiz < 50 or delay > 5:
            risk_level = "Red (Critical Risk)"
        elif att < 80 or quiz < 70 or delay > 1:
            risk_level = "Yellow (Moderate Risk)"
            
        # Parse explanation list to identify the top negative features
        # LIME weights: if we explain "At Risk" class, a POSITIVE weight means the feature increases
        # the probability of being "At Risk". So we look for positive weights when explaining "At Risk".
        negative_features = []
        if explanation_list:
            for rule, weight in explanation_list:
                # Rule is a string like "Attendance_Rate <= 70.0"
                # If weight is positive (it increases At Risk likelihood), this is a risk driver.
                if weight > 0:
                    # Match known features
                    for feat in ['Attendance_Rate', 'Quiz_Average', 'Past_Midterm_Score', 
                                 'LMS_Logins', 'Study_Hours_Per_Week', 'Assignment_Submission_Delay', 
                                 'Consistency_Index', 'LMS_Efficiency_Score', 'Forum_Posts']:
                        if feat in rule:
                            negative_features.append((feat, weight))
                            break
        
        # Sort negative features by weight (highest risk driver first)
        negative_features = sorted(negative_features, key=lambda x: x[1], reverse=True)
        risk_drivers = [feat for feat, _ in negative_features]
        
        # Fallback check if explanation list is empty
        if not risk_drivers:
            if att < 80: risk_drivers.append('Attendance_Rate')
            if quiz < 70: risk_drivers.append('Quiz_Average')
            if student_features.get('Study_Hours_Per_Week', 10) < 8: risk_drivers.append('Study_Hours_Per_Week')
            if delay > 2: risk_drivers.append('Assignment_Submission_Delay')
            if student_features.get('Consistency_Index', 1) < 0.6: risk_drivers.append('Consistency_Index')

        # Define pedagogical interventions
        intervention_database = {
            'Attendance_Rate': {
                'title': 'Attendance & Engagement Recovery',
                'priority': 'Critical',
                'action': (f"Attendance rate is currently {att:.1f}% (below standard threshold of 80%). "
                           "Mandate weekly face-to-face check-ins with an academic advisor. "
                           "Register for peer-led lecture reviews and issue an automated SMS check-in "
                           "for any missed live sessions."),
                'timeline': 'Immediate (Within 48 hours)'
            },
            'Quiz_Average': {
                'title': 'Academic Remediation & Tutoring',
                'priority': 'Critical',
                'action': (f"Current quiz average is {quiz:.1f}/100. Assign a dedicated peer mentor "
                           "for the course module. Unlock remedial mock quizzes on the LMS and "
                           "schedule attendance at weekly office-hour review sessions."),
                'timeline': 'Weekly (Starting this week)'
            },
            'Past_Midterm_Score': {
                'title': 'Exam Strategy & Remedial Review',
                'priority': 'High',
                'action': (f"Midterm score of {student_features.get('Past_Midterm_Score', 0):.1f}/100 indicates "
                           "gaps in core conceptual understanding. Provide access to specific video tutorials "
                           "covering midterm topics and allow the student to complete a post-exam correction sheet "
                           "to recoup partial credit and reinforce concepts."),
                'timeline': 'Mid-semester target'
            },
            'LMS_Logins': {
                'title': 'Digital LMS Activity Booster',
                'priority': 'Medium',
                'action': (f"LMS interactions are low ({student_features.get('LMS_Logins', 0)} total logins). "
                           "Configure daily automated email alerts summarizing module progress. "
                           "Introduce gamified mini-tasks on the LMS with interactive progress tracking "
                           "to increase platform visits."),
                'timeline': 'Continuous'
            },
            'Study_Hours_Per_Week': {
                'title': 'Structured Study Scheduling',
                'priority': 'High',
                'action': (f"Weekly study hours are {student_features.get('Study_Hours_Per_Week', 0):.1f} hours, "
                           "which falls short of the recommended 10 hours. Set up a structured study calendar "
                           "using the Pomodoro technique. Suggest reserving 2 hours daily in the campus "
                           "learning center."),
                'timeline': 'Within 7 days'
            },
            'Assignment_Submission_Delay': {
                'title': 'Time Management & Task Scaffolding',
                'priority': 'High',
                'action': (f"Assignments are delayed by an average of {delay:.1f} days. Implement task scaffolding "
                           "by breaking major assignments into smaller weekly milestones. Establish "
                           "progressive check-ins with the instructor to ensure progress."),
                'timeline': 'Continuous'
            },
            'Consistency_Index': {
                'title': 'Rhythm & Study Consistency Plan',
                'priority': 'Medium',
                'action': (f"Weekly study patterns show high volatility (Consistency Index: "
                           f"{student_features.get('Consistency_Index', 0)*100:.1f}%). Help the student set up "
                           "a recurrent weekly study timetable. Set automated system reminders on designated "
                           "study days to lock in consistent routines."),
                'timeline': 'Next 7 days'
            },
            'Forum_Posts': {
                'title': 'Collaborative Social Learning',
                'priority': 'Low',
                'action': (f"The student has made only {student_features.get('Forum_Posts', 0)} forum contributions. "
                           "Encourage posting at least one question or answering a classmate's post weekly. "
                           "Assign the student to a 4-person peer-discussion board group."),
                'timeline': 'Weekly'
            }
        }

        # Select relevant interventions based on risk drivers
        for driver in risk_drivers:
            if driver in intervention_database:
                interventions.append(intervention_database[driver])
                
        # Append default intervention if nothing else was added
        if not interventions:
            interventions.append({
                'title': 'Continuous Enrichment & Peer Leadership',
                'priority': 'Enrichment',
                'action': ("Maintain current high-performance habits. Recommend the student for a Peer Tutor role "
                           "or student-led review lead. Suggest advanced supplementary readings and research-track modules."),
                'timeline': 'Ongoing'
            })

        return {
            'risk_level': risk_level,
            'risk_drivers': risk_drivers[:3],
            'interventions': interventions[:3]
        }
