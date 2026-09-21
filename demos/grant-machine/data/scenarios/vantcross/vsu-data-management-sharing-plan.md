---
doc_id: vsu-data-management-sharing-plan
title: Data Management and Sharing Plan
doc_type: md
date: '2026-09-21'
synthetic: true
generator: generate_vault.py
seed_sha256: ad886da90abec79d7862788a5c5edb5761ebf1eeda70a2b7466bd1bee1c11887
---
## Data Management and Sharing Plan

**Data Types and Standards**
The proposed project, *Mitochondrial Quality Control as a Determinant of Muscle Insulin Sensitivity* (MQC), will generate diverse datasets encompassing metabolic phenotyping metrics, multi-omics profiles (transcriptomic and proteomic), and high-resolution imaging data. All raw sequencing data will adhere to the FASTQ standard, while processed gene expression matrices will follow the GEO2R-compatible formats. Imaging data from the Pellworth Metabolic Core and Tessaly Imaging Consortium collaborators will be stored in OME-TIFF format to ensure interoperability with standard bioinformatics pipelines. Metadata for all datasets will be documented using the NIH Minimum Information About a Microarray Experiment (MIAME) guidelines where applicable, and structured according to the FAIR (Findable, Accessible, Interoperable, Reusable) principles.

**Repository Deposit and Timeline for Sharing**
Upon publication of results, de-identified primary data will be deposited in publicly accessible repositories within 60 days of acceptance for publication. Specifically:
*   **Sequencing Data:** Raw and processed sequencing data will be submitted to the Gene Expression Omnibus (GEO) under accession numbers assigned by Vantcross State University’s Office of Sponsored Programs.
*   **Metabolic Phenotyping Data:** Tabulated metabolic rates and body composition metrics will be deposited in the NIH BioData Point platform or a discipline-specific equivalent such as Metabolomics Workbench, contingent on data type compatibility.
*   **Imaging Data:** High-resolution cryo-electron microscopy and light microscopy images will be archived in the Electron Microscopy Public Image Archive (EMPIAR) or Zenodo for broader accessibility.

Data sharing will occur simultaneously with the publication of associated peer-reviewed manuscripts. No more than 60 days shall elapse between the public availability of the manuscript and the availability of the underlying data. In cases where immediate public release is prohibited by law or ethical constraints, restricted access mechanisms will be employed as described below.

**Access Controls for Human-Derived Data**
The MQC project involves a human cohort component subject to IRB oversight (Protocol #HS-2026-045, approved 2026-03-15, expiring 2027-03-15). To protect participant privacy, no individually identifiable health information will be shared publicly. All human-derived data will undergo de-identification in accordance with HIPAA Safe Harbor standards prior to deposition. Access to any potentially re-identifiable data will be managed through the dbGaP (Database of Genotypes and Phenotypes) repository, requiring controlled access via an approved application process. Principal Investigator Dr. Rurik Anselmi and Co-PI Dr. Pernille Adeyemo-Strand retain primary responsibility for verifying that all data shared meet these privacy requirements.

**Preservation Responsibilities**
Vantcross State University assumes long-term preservation responsibilities for all data generated under this award. The university’s High-Performance Computing cluster and institutional repository will serve as the primary backup infrastructure, ensuring redundancy beyond the public repositories. Data will be retained for a minimum of three years after the final expenditure report is submitted to the NIH, or longer if required by specific funder mandates or journal policies. Dr. Corwin Blathwaite, Executive Director of Sponsored Programs, will oversee compliance with these retention schedules, coordinating with Vantcross’s IT services to ensure data integrity and format migration as necessary to prevent obsolescence.

**Data Management Oversight**
Dr. Anselmi and Dr. Adeyemo-Strand will conduct quarterly reviews of data management activities to ensure adherence to this plan. Any significant deviations, such as changes in data volume or storage requirements due to unexpected analytical needs, will be documented and reported to the Office of Sponsored Programs. Collaborators from the Pellworth Metabolic Core and Drumlin Analytical Institute are required to adhere to these data standards and share their respective datasets with Vantcross for aggregation into the central project archive prior to external deposition. This plan ensures that the scientific community can access, validate, and build upon the findings of the MQC project, maximizing the impact of NIH funding.
