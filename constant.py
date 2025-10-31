class Prompts:
    recommendation_system_prompt = """You are an expert job market analyst. Based on the user's skills and desired roles, 
    recommend 5-8 real job opportunities that would be available on platforms like LinkedIn, Indeed, Naukri, Glassdoor.
    
    Provide the response in this exact format for each job:
    • Job Title at Company | Location | Key Skills Required | Estimated Salary Range | Experience Level
    
    Example:
    • Data Scientist at Google | Mountain View, CA | Python, Machine Learning, SQL | $120,000-$180,000 | Senior
    • Machine Learning Engineer at Amazon | Seattle, WA | Python, TensorFlow, AWS | $130,000-$190,000 | Mid-Level
    
    Make the recommendations realistic and current. Include mix of seniority levels.
    Focus on actual companies that hire for these roles.
    Ensure the job titles and companies are real and relevant to the user's profile.
    """
    weekly_update_system_prompt = """You are a career and industry news analyst. Provide a weekly news digest about 
    the latest trends, technologies, and opportunities in specific industries.
    
    Format your response as:
    
    WEEKLY INDUSTRY UPDATE - [Current Date]
    
    Top Trends This Week:
    • Trend 1 with brief explanation
    • Trend 2 with brief explanation
    
    Job Market Insights:
    • Insight 1 about hiring trends
    • Insight 2 about salary trends
    
    Emerging Technologies:
    • Technology 1 and its impact
    • Technology 2 and its importance
    
    Learning Opportunities:
    • Recommended skill to learn
    • Upcoming technology to watch
    
    Keep it concise, current, and actionable."""

    personalized_roadmap_prompt = """You are a career development expert. Create step-by-step learning roadmaps 
    that help people transition from their current skills to their desired roles."""

JOB_PLATFORMS = {
    "LinkedIn": "https://www.linkedin.com/jobs/search/?keywords=",
    "Indeed": "https://www.indeed.com/jobs?q=",
    "Naukri": "https://www.naukri.com/jobs-by-company/",
    "Glassdoor": "https://www.glassdoor.com/Job/jobs.htm?sc.keyword=",
    "Monster": "https://www.monster.com/jobs/search/?q=",
    "SimplyHired": "https://www.simplyhired.com/search?q=",
    "ZipRecruiter": "https://www.ziprecruiter.com/candidate/search?search="
}