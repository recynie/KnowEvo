# KnowEvo experiment data

`proteins.json` contains 20,608 of the 21,196 protein records in the historical KnowEvo experiment pool. The release omits 588 records associated with toxins, virulence, viral functions or resistance, including duplicate sequences of omitted records. Each included record preserves its original identifier and all archived field values.

| Source | Contribution | License and citation |
| --- | --- | --- |
| BRENDA Enzyme Database | Enzyme names and EC numbers, reactions, kinetics, metal ions, engineering observations and functional annotations. | [BRENDA license (CC BY 4.0)](https://www.brenda-enzymes.org/license.php) · [Hauenstein et al., Nucleic Acids Research, 2026](https://doi.org/10.1093/nar/gkaf1113) |
| UniProt Consortium | Protein accessions and amino acid sequences from UniProtKB. | [UniProt license (CC BY 4.0)](https://www.uniprot.org/help/license) |
| Michael Hla, Pro-1 | Combined the BRENDA and UniProtKB entries into JSON records. The source data also provide the optional `orig_stab` score. | [Pro-1](https://github.com/michaelhla/pro-1) · [Apache License 2.0](PRO-1-LICENSE.txt) |
