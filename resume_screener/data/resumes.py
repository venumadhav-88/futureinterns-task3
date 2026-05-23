"""
Synthetic resume dataset for demonstration.
In production, replace with real resume data from Kaggle or PDF parsing.
"""

RESUMES = [
    {
        "id": "R001",
        "name": "Arjun Sharma",
        "email": "arjun.sharma@email.com",
        "text": """
        Arjun Sharma | Hyderabad, India | arjun.sharma@email.com
        
        SUMMARY
        Experienced Data Scientist with 4 years of expertise in machine learning, deep learning, and NLP.
        Proven track record in building end-to-end ML pipelines and deploying models to production.
        
        EDUCATION
        M.Tech in Computer Science – IIT Hyderabad, 2020
        B.Tech in Information Technology – JNTU Hyderabad, 2018
        
        TECHNICAL SKILLS
        Programming: Python, R, SQL, Scala
        ML Frameworks: TensorFlow, PyTorch, scikit-learn, Keras
        NLP: spaCy, NLTK, Hugging Face Transformers, BERT
        Data Engineering: Apache Spark, Hadoop, Kafka
        Cloud: AWS (SageMaker, S3, EC2), GCP (BigQuery, Vertex AI)
        Visualization: Matplotlib, Seaborn, Tableau, Power BI
        Tools: Docker, Kubernetes, MLflow, Git, Jupyter
        
        EXPERIENCE
        Senior Data Scientist – TechCorp India (2021–Present)
        - Built NLP pipeline for sentiment analysis on 2M+ customer reviews using BERT
        - Developed recommendation engine using collaborative filtering (30% uplift in CTR)
        - Deployed ML models using Docker/Kubernetes on AWS SageMaker
        - Led a team of 3 junior data scientists
        
        Data Analyst – Analytics Hub (2020–2021)
        - Performed EDA and statistical analysis on large datasets using Python and SQL
        - Built dashboards in Tableau for business stakeholders
        
        PROJECTS
        - Resume Screening System using TF-IDF and cosine similarity
        - Real-time fraud detection with XGBoost (AUC: 0.97)
        - Chatbot using BERT fine-tuning for customer support automation
        
        CERTIFICATIONS
        - AWS Certified Machine Learning Specialty
        - Google Professional Data Engineer
        - DeepLearning.AI TensorFlow Developer
        """
    },
    {
        "id": "R002",
        "name": "Priya Mehta",
        "email": "priya.mehta@email.com",
        "text": """
        Priya Mehta | Bangalore, India | priya.mehta@email.com
        
        SUMMARY
        Machine Learning Engineer with 3 years of experience specializing in computer vision and deep learning.
        Strong background in Python, TensorFlow, and model optimization for production systems.
        
        EDUCATION
        B.E. in Electronics & Communication – VTU Bangalore, 2021
        
        TECHNICAL SKILLS
        Programming: Python, C++, MATLAB
        ML/DL: TensorFlow, Keras, OpenCV, YOLO, CNN architectures
        Data Science: pandas, NumPy, scikit-learn, matplotlib
        Cloud: Azure ML, AWS S3
        Tools: Git, Docker, Jupyter, VS Code
        
        EXPERIENCE
        ML Engineer – VisionAI Labs (2022–Present)
        - Developed object detection pipeline using YOLOv8 achieving 94% mAP
        - Optimized CNN models for edge deployment (50% reduction in inference time)
        - Built automated data labeling pipeline saving 200+ hours/month
        
        Junior ML Engineer – Startup X (2021–2022)
        - Implemented image classification models for e-commerce product categorization
        - Used transfer learning with ResNet50 (92% accuracy on 100k images)
        
        PROJECTS
        - Face mask detection system deployed on Raspberry Pi
        - Automated invoice extraction using OCR and NLP
        - Traffic sign recognition for autonomous vehicle simulation
        
        CERTIFICATIONS
        - Microsoft Azure AI Engineer Associate
        - DeepLearning.AI Computer Vision Specialization
        """
    },
    {
        "id": "R003",
        "name": "Rahul Verma",
        "email": "rahul.verma@email.com",
        "text": """
        Rahul Verma | Mumbai, India | rahul.verma@email.com
        
        SUMMARY
        Fresh graduate passionate about data science and analytics. Strong fundamentals in Python,
        statistics, and machine learning. Looking for an entry-level data science opportunity.
        
        EDUCATION
        B.Sc. in Statistics – University of Mumbai, 2024
        
        TECHNICAL SKILLS
        Programming: Python (intermediate), R (basic), SQL (basic)
        Libraries: pandas, NumPy, matplotlib, scikit-learn
        Tools: Jupyter Notebook, Excel, Git
        
        EXPERIENCE
        Data Science Intern – Analytics Co. (June–Aug 2023)
        - Performed data cleaning and EDA on sales datasets
        - Built basic regression models to predict customer churn
        - Created visualizations using matplotlib and seaborn
        
        PROJECTS
        - Titanic survival prediction using Logistic Regression (Kaggle: top 30%)
        - House price prediction using Linear Regression
        - COVID-19 data analysis and visualization dashboard
        
        COURSEWORK
        Machine Learning, Statistical Modeling, Probability Theory, Data Mining
        
        CERTIFICATIONS
        - Coursera Machine Learning by Andrew Ng
        - Kaggle Python and ML courses
        """
    },
    {
        "id": "R004",
        "name": "Sneha Patel",
        "email": "sneha.patel@email.com",
        "text": """
        Sneha Patel | Pune, India | sneha.patel@email.com
        
        SUMMARY
        Data Engineer with 5 years of experience building robust data pipelines and warehouses.
        Expert in Apache Spark, Kafka, and cloud data platforms. Strong Python and SQL skills.
        
        EDUCATION
        B.Tech in Computer Science – Pune University, 2019
        
        TECHNICAL SKILLS
        Programming: Python, Java, Scala, SQL
        Big Data: Apache Spark, Hadoop, Kafka, Hive, HBase
        Cloud: AWS (Glue, Redshift, EMR, Lambda), GCP (Dataflow, BigQuery)
        Databases: PostgreSQL, MySQL, MongoDB, Cassandra
        Tools: Airflow, dbt, Docker, Terraform, Git
        ML Basics: scikit-learn, pandas, NumPy
        
        EXPERIENCE
        Senior Data Engineer – DataFlow Inc. (2021–Present)
        - Architected real-time data streaming pipeline processing 10M events/day using Kafka + Spark
        - Built ETL pipelines with Apache Airflow reducing data latency by 60%
        - Optimized BigQuery queries reducing costs by 40%
        
        Data Engineer – InfoSystems (2019–2021)
        - Built batch processing jobs in PySpark for data transformation
        - Migrated on-premise data warehouse to AWS Redshift
        
        PROJECTS
        - Real-time recommendation system with Kafka + Redis
        - Automated data quality monitoring framework
        
        CERTIFICATIONS
        - AWS Certified Data Analytics Specialty
        - Google Professional Data Engineer
        - Databricks Certified Associate Developer (Apache Spark)
        """
    },
    {
        "id": "R005",
        "name": "Vikram Nair",
        "email": "vikram.nair@email.com",
        "text": """
        Vikram Nair | Chennai, India | vikram.nair@email.com
        
        SUMMARY
        NLP Research Engineer with 6 years of experience in natural language processing, computational
        linguistics, and large language models. Published researcher with expertise in BERT, GPT, and
        transformer architectures.
        
        EDUCATION
        M.S. in Computational Linguistics – IIT Madras, 2018
        B.Tech in CSE – NIT Trichy, 2016
        
        TECHNICAL SKILLS
        Programming: Python, C++, Java
        NLP/ML: Hugging Face Transformers, spaCy, NLTK, Gensim, BERT, GPT, T5, LLaMA
        ML Frameworks: PyTorch, TensorFlow, JAX
        Data: pandas, NumPy, SQL
        Cloud: AWS, GCP, Azure
        Tools: MLflow, Weights & Biases, Docker, Kubernetes, Git
        
        EXPERIENCE
        Senior NLP Engineer – NLP Solutions Ltd. (2020–Present)
        - Fine-tuned LLMs (BERT, T5, GPT-3) for domain-specific tasks
        - Built multilingual NER system for 12 Indian languages (F1: 0.89)
        - Led development of conversational AI achieving 85% user satisfaction
        - Published 3 papers at ACL, EMNLP conferences
        
        NLP Engineer – AI Research Lab (2018–2020)
        - Developed text summarization system using extractive and abstractive methods
        - Built question answering system on custom knowledge base
        
        PROJECTS
        - Legal document analysis using LLMs
        - Hate speech detection in low-resource languages
        - Multilingual sentiment analysis API
        
        CERTIFICATIONS
        - DeepLearning.AI NLP Specialization
        - Stanford CS224N Teaching Assistant
        """
    },
    {
        "id": "R006",
        "name": "Divya Krishnan",
        "email": "divya.krishnan@email.com",
        "text": """
        Divya Krishnan | Delhi, India | divya.krishnan@email.com
        
        SUMMARY
        Business Analyst with 4 years of experience in data analysis, visualization, and business intelligence.
        Proficient in Excel, SQL, Tableau, and Power BI. Transitioning to data science with self-taught Python.
        
        EDUCATION
        MBA in Business Analytics – Delhi University, 2020
        B.Com – Delhi College of Commerce, 2018
        
        TECHNICAL SKILLS
        BI Tools: Tableau, Power BI, Looker, Google Data Studio
        Programming: SQL (advanced), Python (basic), Excel (advanced)
        Analytics: A/B Testing, Statistical Analysis, Forecasting
        Soft Skills: Stakeholder Management, Presentation, Problem Solving
        
        EXPERIENCE
        Business Analyst – ConsultCo (2021–Present)
        - Built dashboards in Tableau and Power BI for C-level reporting
        - Performed SQL-based analysis on 50M+ row databases
        - Led A/B testing initiative increasing conversion by 18%
        
        Junior Analyst – Marketing Agency (2020–2021)
        - Automated Excel reports using VBA and Python scripts
        - Conducted market research and competitive analysis
        
        PROJECTS
        - Customer segmentation using K-means clustering in Python
        - Sales forecasting dashboard with Tableau
        
        CERTIFICATIONS
        - Tableau Desktop Specialist
        - Google Data Analytics Professional Certificate
        """
    },
    {
        "id": "R007",
        "name": "Kiran Reddy",
        "email": "kiran.reddy@email.com",
        "text": """
        Kiran Reddy | Hyderabad, India | kiran.reddy@email.com
        
        SUMMARY
        MLOps Engineer with 4 years of experience bridging machine learning and DevOps.
        Expert in CI/CD for ML pipelines, model monitoring, and cloud-native ML deployments.
        
        EDUCATION
        B.Tech in CSE – Osmania University, 2020
        
        TECHNICAL SKILLS
        Programming: Python, Bash, Go
        MLOps: MLflow, Kubeflow, Seldon, BentoML, DVC
        Cloud: AWS (SageMaker, ECS, EKS), Azure ML, GCP Vertex AI
        DevOps: Docker, Kubernetes, Terraform, GitHub Actions, Jenkins
        ML: scikit-learn, TensorFlow, PyTorch (basic)
        Monitoring: Prometheus, Grafana, Evidently AI
        
        EXPERIENCE
        MLOps Engineer – CloudML Systems (2021–Present)
        - Built end-to-end ML platform serving 100+ models in production
        - Reduced model deployment time from 2 weeks to 2 hours using Kubeflow
        - Implemented model drift monitoring system catching 95% of issues early
        - Set up feature store using Feast reducing training time by 40%
        
        DevOps Engineer – IT Services (2020–2021)
        - Managed CI/CD pipelines for 20+ microservices
        - Kubernetes cluster management for production workloads
        
        PROJECTS
        - Automated model retraining pipeline with A/B testing
        - Cost optimization tool for cloud ML workloads (saved $50K/year)
        
        CERTIFICATIONS
        - AWS Certified DevOps Engineer Professional
        - Certified Kubernetes Administrator (CKA)
        - HashiCorp Certified Terraform Associate
        """
    },
    {
        "id": "R008",
        "name": "Ananya Gupta",
        "email": "ananya.gupta@email.com",
        "text": """
        Ananya Gupta | Kolkata, India | ananya.gupta@email.com
        
        SUMMARY
        Recent B.Tech graduate with strong interest in artificial intelligence and machine learning.
        Completed several online courses and personal projects. Eager to start a career in AI/ML.
        
        EDUCATION
        B.Tech in IT – West Bengal University of Technology, 2024
        CGPA: 8.2/10
        
        TECHNICAL SKILLS
        Programming: Python, Java, C++
        ML Libraries: scikit-learn, TensorFlow (basics), pandas, NumPy, matplotlib
        Other: SQL, HTML/CSS, Git
        
        EXPERIENCE
        No full-time work experience.
        
        Academic Projects
        - Spam email classifier using Naive Bayes (95% accuracy on test set)
        - Handwritten digit recognition using CNN in TensorFlow
        - Student grade prediction using Random Forest
        - Sentiment analysis of movie reviews using NLTK
        
        COURSEWORK
        Data Structures, Algorithms, Database Management, Machine Learning, AI
        
        CERTIFICATIONS
        - IBM Data Science Professional Certificate (Coursera)
        - Kaggle Pandas and ML courses
        - NPTEL Machine Learning course
        """
    }
]

JOB_DESCRIPTIONS = {
    "data_scientist": {
        "title": "Senior Data Scientist",
        "company": "TechVentures India",
        "text": """
        We are looking for an experienced Senior Data Scientist to join our AI team.
        
        REQUIRED SKILLS:
        - Strong Python programming skills (4+ years)
        - Machine learning expertise: scikit-learn, TensorFlow or PyTorch
        - Experience with NLP: BERT, transformers, spaCy, NLTK
        - Data manipulation: pandas, NumPy, SQL
        - Statistics and probability knowledge
        - Experience with cloud platforms (AWS, GCP, or Azure)
        - Model deployment and MLOps experience
        - Deep learning knowledge
        
        PREFERRED SKILLS:
        - Hugging Face Transformers
        - Apache Spark
        - Docker and Kubernetes
        - MLflow or similar experiment tracking
        - Experience with LLMs (GPT, BERT, T5)
        
        RESPONSIBILITIES:
        - Design and implement ML/NLP solutions
        - Lead end-to-end model development lifecycle
        - Collaborate with engineering teams for deployment
        - Mentor junior data scientists
        
        REQUIREMENTS:
        - 3+ years experience in data science
        - Master's degree in CS, Statistics, or related field preferred
        - Strong problem-solving and communication skills
        """
    },
    "ml_engineer": {
        "title": "Machine Learning Engineer",
        "company": "AI Innovations Ltd",
        "text": """
        Seeking a skilled Machine Learning Engineer to build production-grade ML systems.
        
        REQUIRED SKILLS:
        - Python programming (3+ years)
        - Deep learning frameworks: TensorFlow, PyTorch, Keras
        - MLOps: Docker, Kubernetes, CI/CD pipelines
        - Cloud platforms: AWS SageMaker, Azure ML, or GCP Vertex AI
        - Model optimization and deployment
        - Git and version control
        
        PREFERRED SKILLS:
        - MLflow, Kubeflow, or similar ML platforms
        - scikit-learn, pandas, NumPy
        - Monitoring: Prometheus, Grafana
        - Feature stores (Feast, Tecton)
        - Scala or Go (bonus)
        
        RESPONSIBILITIES:
        - Build and deploy ML pipelines to production
        - Optimize models for performance and scalability
        - Implement monitoring and retraining workflows
        - Work closely with data scientists and software engineers
        
        REQUIREMENTS:
        - 2+ years in ML engineering or related field
        - B.Tech/B.E. in CS or equivalent
        - Strong software engineering fundamentals
        """
    },
    "data_engineer": {
        "title": "Senior Data Engineer",
        "company": "DataFlow Corp",
        "text": """
        Looking for a Senior Data Engineer to build and maintain our data infrastructure.
        
        REQUIRED SKILLS:
        - Python and SQL (5+ years)
        - Apache Spark and Hadoop ecosystem
        - Apache Kafka for real-time data streaming
        - Cloud data platforms: AWS (Redshift, Glue, EMR), GCP (BigQuery, Dataflow)
        - Data pipeline orchestration: Apache Airflow
        - ETL/ELT design and implementation
        
        PREFERRED SKILLS:
        - dbt for data transformation
        - Terraform for infrastructure as code
        - Scala or Java (bonus)
        - Cassandra, MongoDB, or other NoSQL databases
        - Data quality frameworks
        
        RESPONSIBILITIES:
        - Design and build scalable data pipelines
        - Architect cloud-based data warehouse solutions
        - Ensure data quality and reliability
        - Optimize data processing performance
        
        REQUIREMENTS:
        - 4+ years in data engineering
        - Strong understanding of distributed systems
        - Experience with large-scale data processing
        """
    },
    "nlp_engineer": {
        "title": "NLP Research Engineer",
        "company": "LanguageAI Labs",
        "text": """
        Seeking an NLP Engineer with strong research background and hands-on experience.
        
        REQUIRED SKILLS:
        - Python programming
        - NLP expertise: spaCy, NLTK, Hugging Face Transformers
        - Deep learning: PyTorch or TensorFlow
        - Transformer models: BERT, GPT, T5, RoBERTa
        - Text processing: tokenization, embeddings, named entity recognition
        - Research paper reading and implementation skills
        
        PREFERRED SKILLS:
        - Large Language Models (LLMs): GPT-3/4, LLaMA, Mistral
        - Fine-tuning and prompt engineering
        - Multilingual NLP
        - Information extraction and question answering
        - MLflow, Weights & Biases
        
        RESPONSIBILITIES:
        - Research and implement state-of-the-art NLP models
        - Build NLP pipelines for text analysis
        - Fine-tune language models for specific domains
        - Write technical documentation and reports
        
        REQUIREMENTS:
        - 2+ years in NLP/ML research or engineering
        - M.S. or PhD in CS, NLP, or related field preferred
        """
    }
}
