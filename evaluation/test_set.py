"""Assignment 4 new test set: 30 cohort test cases (15 common, 10 rare, 5 difficult).

None of these cases was used in Assignment 3 (TC-01 to TC-39 are functional tests; the A3
evaluation reported overall metrics and 8 groups, Table 03-19). Data: the fixed test period
20 May to 8 June 2016 (46,989 appointments), which no model was trained or calibrated on.

Correct answer of each case = the observed no-show rate of the whole cohort (real outcomes).
"""

from __future__ import annotations

CASES = [
    # id, kind, description, pandas query on the feature table
    ("NT-01", "common", "Same-day booking", "lead_days == 0"),
    ("NT-02", "common", "Booked 1 to 7 days ahead", "1 <= lead_days <= 7"),
    ("NT-03", "common", "Booked 8 to 30 days ahead", "8 <= lead_days <= 30"),
    ("NT-04", "common", "Booked 31 to 60 days ahead", "31 <= lead_days <= 60"),
    ("NT-05", "common", "Age 18 to 39", "18 <= age <= 39"),
    ("NT-06", "common", "Age 40 to 59", "40 <= age <= 59"),
    ("NT-07", "common", "Age under 18", "age < 18"),
    ("NT-08", "common", "Female patients", "female == 1"),
    ("NT-09", "common", "Male patients", "female == 0"),
    ("NT-10", "common", "No known history", "prior_appts == 0"),
    ("NT-11", "common", "Earlier visits, none missed", "prior_appts >= 1 and prior_noshows == 0"),
    ("NT-12", "common", "Visit on a Monday", "weekday == 0"),
    ("NT-13", "common", "Visit on a Friday", "weekday == 4"),
    ("NT-14", "common", "Booked in the morning (7 to 11 h)", "7 <= booking_hour <= 11"),
    ("NT-15", "common", "Booked in the afternoon (12 to 17 h)", "12 <= booking_hour <= 17"),
    ("NT-16", "rare", "Booked more than 60 days ahead", "lead_days > 60"),
    ("NT-17", "rare", "Age 85 and over", "age >= 85"),
    ("NT-18", "rare", "Three or more earlier no-shows", "prior_noshows >= 3"),
    ("NT-19", "rare", "Missed every earlier visit (2 or more)",
     "prior_appts >= 2 and prior_noshows == prior_appts"),
    ("NT-20", "rare", "Booked early or late (before 7 h or after 18 h)",
     "booking_hour < 7 or booking_hour > 18"),
    ("NT-21", "rare", "Infants (age 0)", "age == 0"),
    ("NT-22", "rare", "Ten or more earlier visits", "prior_appts >= 10"),
    ("NT-23", "rare", "Age 60 and over, booked 31 or more days ahead",
     "age >= 60 and lead_days >= 31"),
    ("NT-24", "rare", "Under 18, booked 31 or more days ahead", "age < 18 and lead_days >= 31"),
    ("NT-25", "rare", "Exactly one earlier visit, missed",
     "prior_appts == 1 and prior_noshows == 1"),
    ("NT-26", "difficult", "Same-day booking after an earlier no-show (history says risky)",
     "lead_days == 0 and prior_noshows >= 1"),
    ("NT-27", "difficult", "Long lead (15+ days) but 3+ earlier visits all kept",
     "lead_days >= 15 and prior_appts >= 3 and prior_noshows == 0"),
    ("NT-28", "difficult", "Age 60+, booked 8 to 30 days ahead, no known history",
     "age >= 60 and 8 <= lead_days <= 30 and prior_appts == 0"),
    ("NT-29", "difficult", "History longer than any seen in training (19+ visits)",
     "prior_appts >= 19"),
    ("NT-30", "difficult", "Child, same-day, two or more earlier no-shows",
     "age < 18 and lead_days == 0 and prior_noshows >= 2"),
]

SAMPLE_PER_CASE = 40   # appointments scored one call at a time per case and run
SEED = 42
