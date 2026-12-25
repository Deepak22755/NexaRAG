
import json
from collections import Counter, defaultdict

backup_file = (
    r"pinecone_backups\pinecone_backup_20261211_140511.json"
)

with open(backup_file, "r", encoding="utf-8") as file:
    vectors = json.load(file)

groups = defaultdict(list)
sources = Counter()

for vector in vectors:
    metadata = vector.get("metadata", {})
    source = metadata.get("source", "UNKNOWN")
    page = metadata.get("page")
    chunk_id = metadata.get("chunk_id")

    sources[source] += 1

    if source == "Attention_all_you_need.pdf":
        groups[(page, chunk_id)].append(vector["id"])

print("\nBACKUP VERIFICATION")
print("-------------------")
print("Total vectors:", len(vectors))
print("Unique vector IDs:", len({v["id"] for v in vectors}))
print("Paper vectors:", sum(len(ids) for ids in groups.values()))
print("Unique paper chunks:", len(groups))

print("\nPaper copies per chunk:")
print(dict(Counter(len(ids) for ids in groups.values())))

print("\nVectors by source:")
for source, count in sorted(sources.items()):
    print(f"{source}: {count}")

if len(vectors) == 1400 and len({v["id"] for v in vectors}) == 1400:
    print("\nBACKUP STRUCTURE VERIFIED")
else:
    print("\nWARNING: Backup count or IDs do not match expectations.")
