import matplotlib.pyplot as plt

static_count = 2209
dynamic_count = 425

labels = ["Static reward-grid", "Dynamic fine-tuning"]
values = [static_count, dynamic_count]

plt.figure(figsize=(8, 4.5))
bars = plt.bar(labels, values)

plt.title("Authoritative experiment dataset composition")
plt.ylabel("Number of records")

for bar, value in zip(bars, values):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        value + max(values) * 0.01,
        str(value),
        ha="center",
        va="bottom",
        fontsize=10
    )

plt.tight_layout()

plt.savefig(
    "dataset_composition_updated.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Static reward-grid:", static_count)
print("Dynamic fine-tuning:", dynamic_count)
print("Total records:", static_count + dynamic_count)
print("Saved as: dataset_composition_updated.png")