import json

with open('data/synthetic_kg.json') as f:
    kg = json.load(f)

print('=== TASK 3 CHAIN VERIFICATION ===\n')

# Step 1
edge1 = [e for e in kg['edges'] if e['source'] == 'disease_RCC' and e['target'] == 'protein_kinase4' and e['relation'] == 'ASSOCIATED_WITH']
print('Step 1: disease_RCC ASSOCIATED_WITH protein_kinase4')
print(f'  Found: {len(edge1) > 0}\n')

# Step 2
edge2 = [e for e in kg['edges'] if e['source'] == 'protein_vegfr' and e['target'] == 'protein_kinase4' and e['relation'] == 'DOWNSTREAM_OF']
print('Step 2: protein_vegfr DOWNSTREAM_OF protein_kinase4')
print(f'  Found: {len(edge2) > 0}\n')

# Step 3
edge3 = [e for e in kg['edges'] if e['source'] == 'drug_sunitinib' and e['target'] == 'protein_vegfr' and e['relation'] == 'TARGETS']
print('Step 3: drug_sunitinib TARGETS protein_vegfr')
print(f'  Found: {len(edge3) > 0}\n')

# Step 4
edge4 = [e for e in kg['edges'] if e['target'] == 'protein_kinase4' and e['relation'] == 'TARGETS']
print('Step 4: Verify NO drug TARGETS protein_kinase4')
print(f'  Found (should be empty): {len(edge4) == 0}\n')

if len(edge1) > 0 and len(edge2) > 0 and len(edge3) > 0 and len(edge4) == 0:
    print('✓ TASK 3 CHAIN IS VALID')
else:
    print('✗ TASK 3 CHAIN HAS ERRORS')
