import csv
import sqlite3
import pandas as pd

# --- PHASE 1: DATA PREP & DATABASE ---

# 1. Connect to database (Creates final_project.db)
conn = sqlite3.connect('final_project.db')
cursor = conn.cursor()

# 2. Clear old tables if you run this multiple times
cursor.execute('DROP TABLE IF EXISTS employment')
cursor.execute('DROP TABLE IF EXISTS people')

# 3. Create Tables (Requirement #3: Normalization)
# We use "gender" here to match your CSV
cursor.execute('''
    CREATE TABLE people (
        person_id INTEGER PRIMARY KEY,
        age INTEGER,
        education TEXT,
        gender TEXT,
        country TEXT
    )
''')

cursor.execute('''
    CREATE TABLE employment (
        emp_id INTEGER PRIMARY KEY,
        person_id INTEGER,
        workclass TEXT,
        occupation TEXT,
        hours_per_week INTEGER,
        income TEXT,
        FOREIGN KEY(person_id) REFERENCES people(person_id)
    )
''')

# 4. Parse CSV (Requirement #2: No Pandas for parsing)
print("Reading CSV and saving to Database...")

# encoding='utf-8-sig' handles potential weird characters in Excel files
with open('adult.csv', 'r', encoding='utf-8-sig') as file:
    reader = csv.DictReader(file)
    
    person_id = 1
    
    for row in reader:
        # Clean the data: Skip rows with '?' (visible in your screenshot row 6)
        # We check values() to see if '?' exists anywhere in the row
        if '?' in row.values(): 
            continue

        try:
            # EXTRACT DATA FROM CSV
            # We match the names EXACTLY to your screenshot headers
            age_val = int(row['age'])
            edu_val = row['education']
            gender_val = row['gender']  # Your screenshot shows 'gender'
            country_val = row['native-country']
            
            work_val = row['workclass']
            occ_val = row['occupation']
            hours_val = int(row['hours-per-week'])
            income_val = row['income']

            # INSERT INTO TABLES
            cursor.execute('INSERT INTO people VALUES (?, ?, ?, ?, ?)', 
                           (person_id, age_val, edu_val, gender_val, country_val))
            
            cursor.execute('INSERT INTO employment (person_id, workclass, occupation, hours_per_week, income) VALUES (?, ?, ?, ?, ?)', 
                           (person_id, work_val, occ_val, hours_val, income_val))
            
            person_id += 1
            
        except KeyError as e:
            print(f"STOP! The code cannot find column: {e}")
            print("Check if your CSV header name is slightly different.")
            break

conn.commit()
print(f"Success! Processed {person_id} rows.")

# 5. Query Data (Requirement #4: SQL Join to Pandas)
print("\n--- Verifying Data with SQL ---")
query = """
SELECT p.age, p.education, p.gender, e.workclass, e.hours_per_week, e.income
FROM people p
JOIN employment e ON p.person_id = e.person_id
"""

df = pd.read_sql(query, conn)
print(df.head())
print(f"Dataframe Shape: {df.shape}")

# Keep connection open if you were continuing, but we close it here to be safe.
conn.close()