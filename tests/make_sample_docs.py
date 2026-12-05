"""Creates 2 fictional sample PDFs (Acme Technologies, not a real company) in documents/.
Each topic sits on its own page so expected page numbers in the testing sheet are exact."""
from pathlib import Path
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak

OUT = Path(__file__).parent.parent / "documents"
OUT.mkdir(exist_ok=True)
ss = getSampleStyleSheet()

POLICY = [
 ("1. Purpose and Scope", ["This HR Policy applies to all permanent and contract employees of Acme Technologies (a fictional company created for this project). It explains working hours, attendance, leave, conduct and information security.", "Managers must apply the policy fairly and consistently. Employees should read the policy during their first week and confirm that they have understood it."]),
 ("2. Working Hours and Flexibility", ["Standard working hours are 9:30 AM to 6:30 PM, Monday to Friday, with a one-hour lunch break. Employees may start work up to one hour earlier or later, provided they complete nine hours including the break.", "Employees may work from home for up to two days per week after their manager approves a weekly plan. Core collaboration hours are 11:00 AM to 4:00 PM, when everyone must be reachable."]),
 ("3. Attendance", ["Attendance is calculated as the number of days present divided by the total working days in the month, shown as a percentage. Approved leave and public holidays are counted as present days.", "Three late arrivals (after 10:30 AM) in one calendar month count as one half-day of leave deduction. Employees are expected to maintain at least 85 percent attendance every quarter. Attendance is recorded through the biometric terminal or the HR portal for remote days."]),
 ("4. Annual Leave", ["Every employee is entitled to 18 days of annual leave per year. Leave accrues at 1.5 days per month of completed service, starting from the date of joining.", "A maximum of 10 unused annual leave days can be carried forward to the next year. Any balance above 10 days lapses on 31 March. Leave requests of more than three consecutive days must be submitted at least two weeks in advance through the HR portal."]),
 ("5. Sick Leave and Casual Leave", ["Employees receive 8 days of paid sick leave and 6 days of casual leave per year. Casual leave cannot be combined with annual leave for more than two consecutive days without manager approval.", "A medical certificate is required when sick leave extends beyond two consecutive days. Employees must inform their manager before 10:00 AM on the first day of sickness."]),
 ("6. Parental Leave", ["Female employees are entitled to 26 weeks of paid maternity leave. Male employees are entitled to 10 working days of paid paternity leave, which must be taken within six months of the child's birth or adoption.", "Employees who adopt a child receive 12 weeks of paid adoption leave. Requests for parental leave should be submitted to HR at least 30 days before the expected start date wherever possible."]),
 ("7. Code of Conduct and Anti-Harassment", ["Acme Technologies has zero tolerance for harassment, discrimination or bullying. Employees must treat colleagues, customers and partners with respect.", "Complaints can be reported to the Internal Complaints Committee at icc@acme.example. All complaints are handled confidentially, and retaliation against the person who raised a complaint is strictly prohibited."]),
 ("8. Data Security and Device Use", ["Passwords must contain at least 12 characters and must be changed every 90 days. Company laptops must use disk encryption and automatic screen lock after five minutes of inactivity.", "Any suspected data breach or lost device must be reported to the IT security team within 24 hours. Confidential files must not be copied to personal cloud storage or personal email accounts."]),
]
HANDBOOK = [
 ("Welcome to Acme Technologies", ["Acme Technologies was founded in 2012 and builds software products for logistics and retail customers. The company has offices in Pune and Bengaluru and about 450 employees.", "This handbook helps new employees understand how the company works, what support is available, and where to find help."]),
 ("Onboarding and Probation", ["During the first week, every new employee receives a laptop, an induction session and a buddy from the same team. Access to systems is arranged by IT before the joining date.", "The probation period is six months. A confirmation review takes place in the sixth month, and the manager shares written feedback with HR."]),
 ("Salary, Payslips and Reimbursements", ["Salaries are paid on the last working day of every month. Payslips are available on the HR portal under the Payroll tab.", "Expense reimbursement claims must be submitted within 30 days of the expense with original bills. Approved claims are paid with the next salary cycle. The monthly internet allowance for remote work is Rs. 1000."]),
 ("Performance Reviews", ["Performance is reviewed twice a year, in April and in October. Each review includes a self-assessment, a manager assessment and a calibration meeting.", "Ratings are given on a scale of 1 to 5, where 3 means meets expectations. Employees rated 4 or 5 become eligible for the annual bonus pool."]),
 ("Learning and Development", ["Each employee has an annual learning budget of Rs. 25000 for courses, books and certifications. Employees also receive 3 paid learning days per year.", "Approval from the manager is required before enrolling in a paid course. Certificates should be uploaded to the learning portal after completion."]),
 ("Resignation and Exit", ["The standard notice period is 60 days for all employees who have completed probation. Employees on probation have a notice period of 30 days.", "The full and final settlement is completed within 45 days of the last working day. An exit interview with HR is conducted in the final week, and all company assets must be returned before the last day."]),
]

def build(name, pages, title):
    doc = SimpleDocTemplate(str(OUT / name), pagesize=A4, title=title)
    story = []
    for i, (h, paras) in enumerate(pages):
        story.append(Paragraph(h, ss["Heading1"])); story.append(Spacer(1, 10))
        for p in paras:
            story += [Paragraph(p, ss["BodyText"]), Spacer(1, 8)]
        if i < len(pages) - 1:
            story.append(PageBreak())
    doc.build(story)

build("Policy.pdf", POLICY, "Acme Technologies HR Policy (sample)")
build("Handbook.pdf", HANDBOOK, "Acme Technologies Employee Handbook (sample)")
print("sample documents written to", OUT)
