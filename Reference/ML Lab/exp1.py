#Candidate Elimination

data = [
    ["sunny", "warm", "normal", "strong", "yes"],
    ["sunny", "warm", "high", "strong", "yes"],
    ["rainy", "cold", "high", "strong", "no"],
    ["sunny", "warm", "high", "weak", "yes"]
]

S = ["∅", "∅", "∅", "∅"]
G = [["?", "?", "?", "?"]]

for row in data:

    x = row[:4]
    y = row[4]

    if y == "yes":

        # Generalize S
        for i in range(4):
            if S[i] == "∅":
                S[i] = x[i]
            elif S[i] != x[i]:
                S[i] = "?"

        # Remove inconsistent G
        G = [h for h in G
             if all(h[i] == "?" or h[i] == x[i]
                    for i in range(4))]

    else:

        newG = []

        for h in G:

            if all(h[i] == "?" or h[i] == x[i]
                   for i in range(4)):

                for i in range(4):

                    if S[i] != "∅" and S[i] != "?":
                        newh = h.copy()
                        newh[i] = S[i]

                        if newh not in newG:
                            newG.append(newh)

            else:
                newG.append(h)

        G = newG


print("Specific Boundary:")
print(S)

print("\nGeneral Boundary:")
for h in G:
    print(h)