import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

class StudentDataGenerator:
    """
    Generates realistic, research-aligned synthetic student datasets mimicking 
    educational environments like the Open University Learning Analytics Dataset (OULAD).
    Includes intelligent feature engineering and simulated temporal sequence logs.
    """
    def __init__(self, seed=42):
        self.seed = seed
        np.random.seed(seed)

    def generate_raw_data(self, num_students=1000):
        # 1. Demographic Features
        genders = np.random.choice(['Male', 'Female'], size=num_students, p=[0.48, 0.52])
        parent_edu = np.random.choice(
            ['High School', 'Associate Degree', 'Bachelor Degree', 'Master Degree', 'PhD'],
            size=num_students,
            p=[0.40, 0.25, 0.20, 0.10, 0.05]
        )
        socioeconomic = np.random.choice(['Low', 'Medium', 'High'], size=num_students, p=[0.35, 0.45, 0.20])
        age = np.random.randint(18, 45, size=num_students)

        # 2. Base Academic Behaviors
        attendance = np.random.normal(loc=82, scale=12, size=num_students)
        attendance = np.clip(attendance, 35, 100)

        study_hours = np.random.normal(loc=12, scale=5, size=num_students)
        study_hours = np.clip(study_hours, 2, 35)

        # 3. Assessment performance (correlated with attendance and study hours)
        # Higher study hours/attendance -> higher exam performance
        midterm_noise = np.random.normal(loc=0, scale=8, size=num_students)
        midterm_score = 0.4 * attendance + 1.2 * study_hours + 35 + midterm_noise
        midterm_score = np.clip(midterm_score, 0, 100)

        quiz_noise = np.random.normal(loc=0, scale=7, size=num_students)
        quiz_avg = 0.35 * attendance + 1.3 * study_hours + 40 + quiz_noise
        quiz_avg = np.clip(quiz_avg, 0, 100)

        # 4. LMS Platform Interactions (Learning Management System)
        # Logins per week, forum posts, resource accesses
        lms_logins = (study_hours * 3.5 + np.random.normal(loc=15, scale=8, size=num_students)).astype(int)
        lms_logins = np.clip(lms_logins, 5, 150)

        forum_posts = np.random.poisson(lam=4.0, size=num_students)
        # Let forum posts correlate slightly with study hours
        forum_posts = (forum_posts + np.clip((study_hours / 6).astype(int), 0, 10))

        resource_access = (lms_logins * 2.2 + np.random.normal(loc=20, scale=12, size=num_students)).astype(int)
        resource_access = np.clip(resource_access, 10, 450)

        # Submission delay (days). Positive = late, negative = early submission
        # Negatively correlated with study hours
        delay_noise = np.random.normal(loc=0.5, scale=2.5, size=num_students)
        submission_delay = 5.0 - (study_hours * 0.4) + delay_noise
        submission_delay = np.clip(submission_delay, -7, 14)

        # 5. Temporal Behavior Generation (12 weeks of data)
        # Let's create weekly study hours and LMS logins for each student to feed LSTM/CNN-LSTM models.
        # We will represent them as columns 'Week1_Hours', ..., 'Week12_Hours', 'Week1_Logins', ..., 'Week12_Logins'
        weekly_hours = []
        weekly_logins = []
        
        for i in range(num_students):
            # Generate a trend: some students are consistent, some drop off, some ramp up
            # Profile choice: 0 = Consistent, 1 = Dropping off (at risk), 2 = Cramming (increasing)
            profile = np.random.choice([0, 1, 2], p=[0.60, 0.25, 0.15])
            
            base_h = study_hours[i]
            base_l = lms_logins[i] / 12.0 # average per week
            
            # Add noise per week
            h_noise = np.random.normal(loc=0, scale=1.5, size=12)
            l_noise = np.random.normal(loc=0, scale=2.0, size=12)
            
            if profile == 0:
                # Consistent trend
                w_h = base_h + h_noise
                w_l = base_l + l_noise
            elif profile == 1:
                # Dropping off (high study hours at first, declining)
                trend = np.linspace(1.5, 0.4, 12)
                w_h = base_h * trend + h_noise
                w_l = base_l * trend + l_noise
            else:
                # Cramming / ramping up (increasing study hours towards exams)
                trend = np.linspace(0.4, 1.6, 12)
                w_h = base_h * trend + h_noise
                w_l = base_l * trend + l_noise
                
            w_h = np.clip(w_h, 0.5, 50)
            w_l = np.clip(w_l, 0, 100)
            
            weekly_hours.append(w_h)
            weekly_logins.append(w_l)

        # Convert temporal logs to DataFrame
        weekly_hours_arr = np.array(weekly_hours)
        weekly_logins_arr = np.array(weekly_logins)

        # Create DataFrame
        df_dict = {
            'Gender': genders,
            'Parental_Education': parent_edu,
            'Socioeconomic_Status': socioeconomic,
            'Age': age,
            'Attendance_Rate': attendance,
            'Study_Hours_Per_Week': study_hours,
            'Past_Midterm_Score': midterm_score,
            'Quiz_Average': quiz_avg,
            'LMS_Logins': lms_logins,
            'Forum_Posts': forum_posts,
            'Resource_Access_Frequency': resource_access,
            'Assignment_Submission_Delay': submission_delay
        }

        # Add weekly temporal columns
        for w in range(12):
            df_dict[f'W{w+1}_Study_Hours'] = weekly_hours_arr[:, w]
            df_dict[f'W{w+1}_LMS_Logins'] = weekly_logins_arr[:, w]

        df = pd.DataFrame(df_dict)
        return df

    def engineer_features(self, df):
        """
        Applies research-inspired intelligent feature engineering:
        - LMS Efficiency Score: quiz performance relative to active logins.
        - Engagement Consistency: measures student reliability based on study hour variations.
        - Risk Indication Index: mathematical combination of negative factors.
        - LMS Engagement Rate: LMS logins per study hour.
        """
        df = df.copy()

        # 1. LMS Efficiency Score (Quiz avg + Midterm / logins)
        # High score means highly effective learning relative to time logged
        df['LMS_Efficiency_Score'] = (df['Quiz_Average'] + df['Past_Midterm_Score']) / (df['LMS_Logins'] + 5)

        # 2. Engagement Consistency (using the standard deviation of weekly study hours)
        weekly_h_cols = [f'W{i}_Study_Hours' for i in range(1, 13)]
        h_stds = df[weekly_h_cols].std(axis=1)
        h_means = df[weekly_h_cols].mean(axis=1)
        # Coefficient of variation = std / (mean + epsilon). Consistent learning has low COV, so Index is high.
        df['Consistency_Index'] = 1.0 - (h_stds / (h_means + 0.1))
        df['Consistency_Index'] = df['Consistency_Index'].clip(0, 1)

        # 3. LMS Engagement Rate (logins per study hour)
        df['LMS_Engagement_Rate'] = df['LMS_Logins'] / (df['Study_Hours_Per_Week'] + 1)

        # 4. Risk Indication Index (Composite academic danger score)
        # 1.0 = highly at risk, 0.0 = completely safe
        norm_attendance = (100 - df['Attendance_Rate']) / 100
        norm_quiz = (100 - df['Quiz_Average']) / 100
        norm_delay = np.clip(df['Assignment_Submission_Delay'], 0, 14) / 14
        df['Risk_Indication_Index'] = 0.45 * norm_quiz + 0.35 * norm_attendance + 0.20 * norm_delay

        return df

    def assign_labels(self, df):
        """
        Assigns labels using a robust, non-linear logic that models real-world risk
        rather than simple linear boundaries. Adds a small amount of noise.
        """
        df = df.copy()
        
        # Base utility calculation
        # High attendance, exam scores, study hours, logins push utility up.
        # Late submissions and low socioeconomic status (proxy for resource constraints) pull down.
        ses_map = {'Low': -2.0, 'Medium': 0.0, 'High': 1.5}
        ses_penalty = df['Socioeconomic_Status'].map(ses_map)

        utility = (
            0.30 * df['Attendance_Rate'] +
            0.20 * df['Quiz_Average'] +
            0.20 * df['Past_Midterm_Score'] +
            0.15 * (df['Study_Hours_Per_Week'] * 2.5) +
            0.10 * (df['LMS_Logins'] / 1.5) -
            2.5 * np.maximum(0, df['Assignment_Submission_Delay']) +
            ses_penalty +
            np.random.normal(loc=0, scale=4, size=len(df)) # research noise
        )

        # Classify labels based on utility boundaries
        labels = []
        for val in utility:
            if val >= 72:
                labels.append('High Performer')
            elif val >= 48:
                labels.append('Average Performer')
            else:
                labels.append('At Risk')

        df['Risk_Level'] = labels
        return df

    def get_processed_dataset(self, num_students=1000):
        """
        Master method to generate, engineer, label, and return student performance dataset.
        """
        raw_df = self.generate_raw_data(num_students)
        engineered_df = self.engineer_features(raw_df)
        labeled_df = self.assign_labels(engineered_df)
        return labeled_df

if __name__ == '__main__':
    generator = StudentDataGenerator()
    data = generator.get_processed_dataset(100)
    print("Generated dataset shape:", data.shape)
    print("Risk levels breakdown:")
    print(data['Risk_Level'].value_counts())
