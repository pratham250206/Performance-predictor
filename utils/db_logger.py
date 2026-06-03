import streamlit as st
import pandas as pd
import datetime

def log_prediction_to_gsheets(student_name, student_data, predicted_class_ml, predicted_class_dl, confidence, engagement_level, consistency_score):
    """
    Logs the student prediction metrics to Google Sheets.
    Degrades gracefully if st-gsheets-connection is not installed or secrets are missing.
    """
    try:
        # 1. Check if the package is installed dynamically to prevent IDE linting errors
        import importlib
        streamlit_gsheets = importlib.import_module("streamlit_gsheets")
        GSheetsConnection = streamlit_gsheets.GSheetsConnection
    except ModuleNotFoundError:
        return False, "Google Sheets connection library ('st-gsheets-connection') is not installed. Please run 'pip install st-gsheets-connection' and restart the app."

    # 2. Check if secrets are configured
    # We inspect if the secrets contain gsheets connection settings.
    # If they are blank/dummy (like in our template) or missing, we return a clear setup instruction.
    secrets_ok = False
    if hasattr(st, "secrets"):
        try:
            # Check if connections.gsheets exists and is not empty or default
            if "connections" in st.secrets and "gsheets" in st.secrets["connections"]:
                gsheets_secrets = st.secrets["connections"]["gsheets"]
                # If spreadsheet is still the template URL or default string, it's not configured
                spreadsheet_val = gsheets_secrets.get("spreadsheet", "")
                private_key_val = gsheets_secrets.get("private_key", "")
                
                if (spreadsheet_val and "YOUR_SPREADSHEET_ID_HERE" not in spreadsheet_val 
                    and private_key_val and "YOUR_PRIVATE_KEY_HERE" not in private_key_val):
                    secrets_ok = True
        except Exception:
            pass

    if not secrets_ok:
        return False, (
            "Google Sheets credentials are not configured. "
            "To log predictions to Google Sheets, please update the placeholders in your `.streamlit/secrets.toml` file "
            "with your Google Service Account credentials and Spreadsheet URL."
        )

    # 3. Create prediction record to append (Parental info removed)
    record = {
        "Student_Name": student_name,
        "Age": int(student_data.get("Age", 0)),
        "Gender": student_data.get("Gender", "N/A"),
        "Timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Attendance_Rate_Pct": float(student_data.get("Attendance_Rate", 0.0)),
        "Study_Hours_Per_Week": float(student_data.get("Study_Hours_Per_Week", 0.0)),
        "Past_Midterm_Score": float(student_data.get("Past_Midterm_Score", 0.0)),
        "Quiz_Average": float(student_data.get("Quiz_Average", 0.0)),
        "LMS_Logins": int(student_data.get("LMS_Logins", 0)),
        "Assignment_Submission_Delay": float(student_data.get("Assignment_Submission_Delay", 0.0)),
        "Predicted_Risk_ML": predicted_class_ml,
        "Predicted_Risk_DL": predicted_class_dl,
        "DL_Confidence_Pct": round(float(confidence), 2),
        "Engagement_Level": engagement_level,
        "Consistency_Score": round(float(consistency_score), 2)
    }
    
    new_row = pd.DataFrame([record])

    # 4. Perform Read-Append-Write
    try:
        # Establish connection using the configuration in st.secrets
        conn = st.connection("gsheets", type=GSheetsConnection)
        
        # Read existing spreadsheet data
        try:
            existing_df = conn.read()
        except Exception:
            # If the spreadsheet is empty/new or has no sheets/data yet, start fresh
            existing_df = None

        if existing_df is not None and not existing_df.empty:
            # Drop old columns (parental/socioeconomic info) if they exist in the sheet
            for col in ["Parental_Education", "Socioeconomic_Status"]:
                if col in existing_df.columns:
                    existing_df = existing_df.drop(columns=[col])
                    
            # Add Student_Name column to older records if not present
            if "Student_Name" not in existing_df.columns:
                existing_df.insert(0, "Student_Name", "Existing Record")
                
            # Concatenate existing and new row
            updated_df = pd.concat([existing_df, new_row], ignore_index=True)
        else:
            updated_df = new_row
            
        # Reorder columns to match the desired clean layout: Student_Name, Age, Gender, Timestamp, etc.
        desired_order = [
            "Student_Name", "Age", "Gender", "Timestamp", "Attendance_Rate_Pct",
            "Study_Hours_Per_Week", "Past_Midterm_Score", "Quiz_Average", "LMS_Logins",
            "Assignment_Submission_Delay", "Predicted_Risk_ML", "Predicted_Risk_DL",
            "DL_Confidence_Pct", "Engagement_Level", "Consistency_Score"
        ]
        
        # Align columns by preferred order, preserving any extra columns at the end
        cols_order = [c for c in desired_order if c in updated_df.columns]
        extra_cols = [c for c in updated_df.columns if c not in desired_order]
        updated_df = updated_df[cols_order + extra_cols]
            
        # Write back the updated dataframe to the Google Sheet
        conn.update(data=updated_df)
        return True, "Prediction successfully logged to Google Sheets!"
        
    except Exception as e:
        return False, f"Failed to write to Google Sheets. Error details: {str(e)}"
