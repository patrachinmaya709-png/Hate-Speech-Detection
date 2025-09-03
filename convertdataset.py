# Python program to convert .tsv file to .csv file
# importing re library
import re

# reading given tsv file
with open("C:\\MajorProject8thsem\\Chinmaya\\english_dataset\\english_dataset\\hasoc2019_en_test-2919.tsv", 'r',encoding='utf-8') as myfile: 
    with open("C:\\MajorProject8thsem\\Chinmaya\\hasoc2019_en_test-2919.csv", 'w',encoding='utf-8') as csv_file:
        for line in myfile:
            # Replace every tab with comma
            fileContent = re.sub("\t", ",", line)
            
            # Writing into csv file
            csv_file.write(fileContent)

# output
print("Successfully made csv file")
