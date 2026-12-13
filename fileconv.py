import pandas as pd

clin = pd.read_csv(r"C:\Users\ARPAN DAS\Desktop\Proj\TCGA.COADREAD.sampleMap_COADREAD_clinicalMatrix", sep="\t")   # add compression="gzip" if it ends in .gz
print(clin.shape)
print(clin.columns.tolist())   # check the exact names in your release