import numpy as np

def fk(shoulder_deg, elbow_deg, L1, L2):
    s = np.radians(shoulder_deg)        # numpy trig needs radians
    e = np.radians(elbow_deg)

    # Step 1: elbow = go L1 in the shoulder's direction
    elbow_x = L1 * np.cos(s)
    elbow_y = L1 * np.sin(s)

    # Step 2: forearm direction = shoulder + elbow
    forearm = s + e

    # Step 3: hand = go L2 from the elbow in the forearm's direction
    hand_x = elbow_x + L2 * np.cos(forearm)
    hand_y = elbow_y + L2 * np.sin(forearm)

    return (round(elbow_x, 2), round(elbow_y, 2)), (round(hand_x, 2), round(hand_y, 2))

print(fk(90, -90, 2, 1))   # should match your Problem 1 answer
print(fk(0, 90, 2, 1))     # Problem 2