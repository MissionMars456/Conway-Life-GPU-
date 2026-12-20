import numpy as np
import time
import os

scale = [10,10]
CurrentFrame, NextFrame = np.zeros((scale[0],scale[1])), np.zeros((scale[0],scale[1]))

CurrentFrame[[0,1,2,2,2], [1,2,0,1,2]] = 1

def find_neighbors(posx, posy):
    neighbors = 0
    for i in (-1,0,1):
        for j in (-1,0,1):
            if not(i == 0 and j == 0):
                row = (posx + i) % scale[0]
                col = (posy + j) % scale[1]
                neighborFrame = CurrentFrame[row][col]

                if neighborFrame == 1:
                    neighbors += 1
    
    return neighbors

def process_next_frame():
    for i in range(10):
        for j in range(10):
            neighbors = find_neighbors(i,j)

            if CurrentFrame[i][j] == 1:
                if neighbors == 2 or neighbors == 3:
                    NextFrame[i][j] = 1
                else:
                    NextFrame[i][j] = 0
            else:
                if neighbors == 3:
                    NextFrame[i][j] = 1

def display_frame():
    for i in range(10):
        for j in range(10):
            if CurrentFrame[i][j] == 1:
                print(" # ", end="")
            else:
                print(" - ", end="")
        print()

while True:
    os.system("clear")
    display_frame()
    process_next_frame()

    CurrentFrame = NextFrame
    NextFrame = np.zeros((scale[0],scale[1]))
    time.sleep(0.25)