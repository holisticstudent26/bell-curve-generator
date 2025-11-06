import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
import io
import base64
import json
from datetime import datetime

# Page configuration
st.set_page_config(
    page_title="Assessment Bell Curve Generator",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
.main-header {
    background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
    padding: 1rem;
    border-radius: 10px;
    color: white;
    text-align: center;
    margin-bottom: 2rem;
}

.score-card {
    background: #f8f9fa;
    padding: 1rem;
    border-radius: 10px;
    border-left: 4px solid #667eea;
    margin: 0.5rem 0;
}

.performance-band {
    padding: 8px;
    margin: 3px 0;
    border-radius: 5px;
    font-weight: bold;
    text-align: center;
}

.stAlert > div {
    padding-top: 0.5rem;
    padding-bottom: 0.5rem;
}
</style>
""", unsafe_allow_html=True)

# Color scheme and ranges (same as before)
COLORS = {
    "Lower Extreme": "#CC6666",
    "Well Below Average": "#D9A066", 
    "Below Average": "#E6D466",
    "Average": "#99CC99",
    "Above Average": "#66B3CC",
    "Well Above Average": "#8099CC",
    "Upper Extreme": "#66CC99"
}

SCALED_SCORE_RANGES = {
    "Lower Extreme": (1, 3),
    "Well Below Average": (4, 5),
    "Below Average": (6, 7),
    "Average": (8, 12),
    "Above Average": (13, 14),
    "Well Above Average": (15, 15),
    "Upper Extreme": (16, 19)
}

STANDARD_SCORE_RANGES = {
    "Lower Extreme": (40, 69),
    "Well Below Average": (70, 79),
    "Below Average": (80, 89),
    "Average": (90, 109),
    "Above Average": (110, 119),
    "Well Above Average": (120, 129),
    "Upper Extreme": (130, 160)
}

# Enhanced assessment data with more complete information
ASSESSMENTS = {
    "KTEA-3": {
        "name": "Kaufman Test of Educational Achievement, 3rd Edition",
        "Reading Related Subtests": {
            "score_type": "standard",
            "tests": [
                "Phonological Processing (PP)", "Letter & Word Recognition (LWR)", 
                "Nonsense Word Decoding (NWD)", "Silent Reading Fluency (SRF)",
                "Reading Comprehension (RC)", "Reading Vocabulary (RV)",
                "Word Recognition Fluency (WRF)", "Decoding Fluency (DF)"
            ]
        },
        "Language & Writing Subtests": {
            "score_type": "standard",
            "tests": [
                "Associational Fluency (AF)", "Listening Comprehension (LC)",
                "Oral Expression (OE)", "Object Naming Facility (ONF)",
                "Written Expression (WE)", "Spelling (SP)",
                "Writing Fluency (WF)", "Letter Naming Facility (LNF)"
            ]
        },
        "Math Subtests": {
            "score_type": "standard",
            "tests": [
                "Math Concepts & Applications (MCA)", "Math Computation (MC)",
                "Math Fluency (MF)"
            ]
        },
        "Composite Scores": {
            "score_type": "standard",
            "tests": [
                "Academic Skills Battery", "Reading", "Written Language", "Math",
                "Sound-Symbol", "Decoding", "Reading Fluency", "Reading Understanding",
                "Oral Language", "Oral Fluency", "Comprehension", "Expression",
                "Orthographic Processing", "Academic Fluency"
            ]
        }
    },
    "WIAT-4": {
        "name": "Wechsler Individual Achievement Test, 4th Edition",
        "Reading Subtests": {
            "score_type": "standard",
            "tests": [
                "Word Reading (WR)", "Orthographic Fluency (OF)", "Pseudoword Decoding (PD)",
                "Decoding Fluency (DF)", "Reading Comprehension (RC)", "Oral Reading Fluency (ORF)"
            ]
        },
        "Writing Subtests": {
            "score_type": "standard",
            "tests": [
                "Alphabet Writing Fluency (AWF)", "Spelling (SP)", "Sentence Composition (SC)",
                "Sentence Writing Fluency (SWF)", "Essay Composition (EC)"
            ]
        },
        "Math Subtests": {
            "score_type": "standard",
            "tests": [
                "Math Problem Solving (MPS)", "Numerical Operations (NO)",
                "Math Fluency: Addition (MA)", "Math Fluency: Subtraction (MS)",
                "Math Fluency: Multiplication (MM)"
            ]
        },
        "Composite Scores": {
            "score_type": "standard",
            "tests": [
                "Total Achievement", "Reading", "Written Expression", "Mathematics",
                "Phonological Processing", "Basic Reading", "Decoding",
                "Oral Language", "Orthographic Processing",
                "Reading Fluency", "Math Fluency", "Writing Fluency"
            ]
        }
    },
    "WISC-V": {
        "name": "Wechsler Intelligence Scale for Children, 5th Edition",
        "Verbal Comprehension": {
            "score_type": "scaled",
            "tests": ["Similarities (SI)", "Vocabulary (VC)", "Information (IN)", "Comprehension (CO)"]
        },
        "Visual-Spatial": {
            "score_type": "scaled",
            "tests": ["Block Design (BD)", "Visual Puzzles (VP)"]
        },
        "Fluid Reasoning": {
            "score_type": "scaled",
            "tests": ["Matrix Reasoning (MR)", "Figure Weights (FW)", "Picture Concepts (PC)", "Arithmetic (AR)"]
        },
        "Working Memory": {
            "score_type": "scaled",
            "tests": ["Digit Span (DS)", "Picture Span (PS)", "Letter-Number Sequencing (LN)"]
        },
        "Processing Speed": {
            "score_type": "scaled",
            "tests": ["Coding (CD)", "Symbol Search (SS)", "Cancellation (CA)"]
        },
        "Index Scores": {
            "score_type": "standard",
            "tests": [
                "Full Scale IQ (FSIQ)", "Verbal Comprehension Index (VCI)",
                "Visual-Spatial Index (VSI)", "Fluid Reasoning Index (FRI)",
                "Working Memory Index (WMI)", "Processing Speed Index (PSI)",
                "General Ability Index (GAI)", "Cognitive Proficiency Index (CPI)"
            ]
        }
    },
    # Add other assessments similarly...
}

def get_score_interpretation(score, score_type):
    """Get interpretation for a score"""
    ranges = SCALED_SCORE_RANGES if score_type == "scaled" else STANDARD_SCORE_RANGES
    mean = 10 if score_type == "scaled" else 100
    std = 3 if score_type == "scaled" else 15

    # Find descriptor
    descriptor = "Unknown"
    for desc, (min_val, max_val) in ranges.items():
        if min_val <= score <= max_val:
            descriptor = desc
            break

    # Calculate percentile
    percentile = stats.norm.cdf(score, mean, std) * 100

    # Calculate standard deviations from mean
    sd_from_mean = (score - mean) / std

    return {
        "descriptor": descriptor,
        "percentile": percentile,
        "sd_from_mean": sd_from_mean,
        "color": COLORS.get(descriptor, "#CCCCCC")
    }

def generate_enhanced_bell_curve(score_type, test_scores, subtest_name, assessment_name, student_names=None):
    """Generate enhanced bell curve visualization"""

    # Set parameters
    if score_type == "scaled":
        score_ranges = SCALED_SCORE_RANGES
        mean, std = 10, 3
        x_min, x_max = 1, 19
        x_label = "Scaled Score"
    else:
        score_ranges = STANDARD_SCORE_RANGES
        mean, std = 100, 15
        x_min, x_max = 40, 160
        x_label = "Standard Score"

    # Create figure with better styling
    plt.style.use('default')
    fig, ax = plt.subplots(figsize=(14, 9))
    fig.patch.set_facecolor('white')

    # Generate bell curve
    x = np.linspace(x_min, x_max, 1000)
    y = stats.norm.pdf(x, mean, std)

    # Plot colored bands with better transparency
    descriptors = ["Lower Extreme", "Well Below Average", "Below Average", "Average", 
                   "Above Average", "Well Above Average", "Upper Extreme"]

    for descriptor in descriptors:
        range_min, range_max = score_ranges[descriptor]
        x_band = x[(x >= range_min) & (x <= range_max)]
        y_band = stats.norm.pdf(x_band, mean, std)
        ax.fill_between(x_band, 0, y_band, alpha=0.6, color=COLORS[descriptor], 
                        label=descriptor, edgecolor='white', linewidth=0.5)

    # Plot main curve with better styling
    ax.plot(x, y, 'k-', linewidth=3, alpha=0.8, zorder=3)

    # Plot test scores with enhanced markers
    if test_scores:
        colors = ['#8B0000', '#006400', '#4B0082', '#FF8C00', '#2F4F4F']
        for i, score in enumerate(test_scores):
            if x_min <= score <= max_val:
                y_point = stats.norm.pdf(score, mean, std)
                color = colors[i % len(colors)]

                # Plot marker
                ax.plot(score, y_point, 'o', markersize=15, markeredgewidth=3, 
                       markeredgecolor=color, markerfacecolor='white', zorder=6)

                # Plot vertical line
                ax.axvline(x=score, color=color, linestyle='--', 
                          linewidth=2, alpha=0.8, zorder=4)

                # Add score label
                label = f'{score}'
                if student_names and i < len(student_names) and student_names[i]:
                    label = f'{student_names[i]}\n{score}'

                ax.text(score, y_point + max(y) * 0.08, label, 
                       ha='center', va='bottom', fontweight='bold', 
                       fontsize=11, color=color, 
                       bbox=dict(boxstyle="round,pad=0.3", facecolor='white', 
                                edgecolor=color, alpha=0.8))

    # Enhanced formatting
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(0, max(y) * 1.25)

    # Better tick marks
    if score_type == "scaled":
        ax.set_xticks(range(1, 20))
        ax.set_xticklabels(range(1, 20), fontsize=10)
    else:
        ticks = range(x_min, x_max + 1, 10)
        ax.set_xticks(ticks)
        ax.set_xticklabels(ticks, fontsize=10)

    ax.set_xlabel(x_label, fontsize=14, fontweight='bold')
    ax.set_ylabel('Probability Density', fontsize=14, fontweight='bold')

    # Enhanced title
    title = f"{assessment_name}"
    if subtest_name:
        title += f"\n{subtest_name}"
    ax.set_title(title, fontsize=16, fontweight='bold', pad=25)

    # Better legend
    ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=11, 
             frameon=True, fancybox=True, shadow=True)

    # Enhanced grid
    ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)
    ax.set_facecolor('#FAFAFA')

    # Add percentile markers
    percentiles = [2, 9, 25, 50, 75, 91, 98]
    percentile_scores = [stats.norm.ppf(p/100, mean, std) for p in percentiles]

    for p, p_score in zip(percentiles, percentile_scores):
        if x_min <= p_score <= x_max:
            ax.axvline(x=p_score, color='gray', linestyle=':', 
                      linewidth=1, alpha=0.5, zorder=1)
            ax.text(p_score, max(y) * 1.15, f'{p}%', ha='center', 
                   fontsize=9, color='gray', alpha=0.7)

    plt.tight_layout()
    return fig

def main():
    # Header
    st.markdown("""
    <div class="main-header">
        <h1>🎯 Assessment Bell Curve Generator</h1>
        <p>Professional visualizations for educational and psychological assessments</p>
    </div>
    """, unsafe_allow_html=True)

    # Sidebar configuration
    with st.sidebar:
        st.header("🔧 Configuration")

        # Assessment selection
        assessment = st.selectbox("Select Assessment", list(ASSESSMENTS.keys()))

        # Show assessment info
        if assessment in ASSESSMENTS:
            st.info(f"**{ASSESSMENTS[assessment]['name']}**")

        # Category selection  
        categories = [k for k in ASSESSMENTS[assessment].keys() if k != 'name']
        category = st.selectbox("Select Category", categories)

        # Subtest selection
        if category in ASSESSMENTS[assessment]:
            subtests = ASSESSMENTS[assessment][category]["tests"]
            score_type = ASSESSMENTS[assessment][category]["score_type"]
        else:
            subtests = []
            score_type = "standard"

        subtest = st.selectbox("Select Subtest/Composite", subtests)

        # Score type display
        score_display = "Scaled Scores (1-19, M=10, SD=3)" if score_type == "scaled" else "Standard Scores (40-160, M=100, SD=15)"
        st.success(f"**Score Type:** {score_display}")

        st.markdown("---")

        # Enhanced score input
        st.header("📊 Student Data")

        # Score parameters
        if score_type == "scaled":
            score_min, score_max = 1, 19
            default_scores = [7, 10, 13]
        else:
            score_min, score_max = 40, 160
            default_scores = [85, 100, 115]

        # Number of students
        num_scores = st.number_input("Number of students", min_value=0, max_value=10, value=3)

        scores = []
        student_names = []

        if num_scores > 0:
            st.subheader("Enter Student Data:")

            for i in range(num_scores):
                col1, col2 = st.columns([2, 1])
                with col1:
                    name = st.text_input(f"Student {i+1} Name", 
                                       value=f"Student {i+1}", 
                                       key=f"name_{i}")
                    student_names.append(name)

                with col2:
                    score = st.number_input(f"Score", 
                                          min_value=score_min, 
                                          max_value=score_max, 
                                          value=default_scores[i] if i < len(default_scores) else (score_min + score_max) // 2,
                                          key=f"score_{i}")
                    scores.append(score)

    # Main content area
    if st.button("🎨 Generate Bell Curve", type="primary", use_container_width=True):

        with st.spinner("Creating visualization..."):
            fig = generate_enhanced_bell_curve(score_type, scores, subtest, 
                                             f"{assessment}", student_names)

            # Display the plot
            st.pyplot(fig, use_container_width=True)

            # Download functionality
            img_buffer = io.BytesIO()
            fig.savefig(img_buffer, format='png', dpi=300, bbox_inches='tight', 
                       facecolor='white', edgecolor='none')
            img_buffer.seek(0)

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{assessment}_{subtest.replace(' ', '_')}_{timestamp}.png"

            st.download_button(
                label="📥 Download High-Resolution PNG",
                data=img_buffer.getvalue(),
                file_name=filename,
                mime="image/png",
                use_container_width=True
            )

        # Score interpretations
        if scores:
            st.markdown("---")
            st.header("📈 Score Interpretations")

            # Create interpretation cards
            cols = st.columns(min(len(scores), 3))
            for i, (score, name) in enumerate(zip(scores, student_names)):
                interpretation = get_score_interpretation(score, score_type)

                with cols[i % 3]:
                    st.markdown(f"""
                    <div class="score-card">
                        <h4 style="color: {interpretation['color']}; margin-top: 0;">{name}</h4>
                        <p><strong>Score:</strong> {score}</p>
                        <p><strong>Performance Level:</strong> {interpretation['descriptor']}</p>
                        <p><strong>Percentile Rank:</strong> {interpretation['percentile']:.0f}th</p>
                        <p><strong>Standard Deviations:</strong> {interpretation['sd_from_mean']:+.1f}</p>
                    </div>
                    """, unsafe_allow_html=True)

    # Performance bands reference
    st.markdown("---")
    st.header("📋 Performance Band Reference")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Scaled Scores (1-19)")
        for desc, (min_val, max_val) in SCALED_SCORE_RANGES.items():
            range_text = f"{min_val}-{max_val}" if max_val != min_val else str(min_val)
            st.markdown(f"""
            <div class="performance-band" style="background-color: {COLORS[desc]}; opacity: 0.8;">
                {desc}: {range_text}
            </div>
            """, unsafe_allow_html=True)

    with col2:
        st.subheader("Standard Scores (40-160)")
        for desc, (min_val, max_val) in STANDARD_SCORE_RANGES.items():
            range_text = f"{min_val}-{max_val}" if max_val != min_val else str(min_val)
            st.markdown(f"""
            <div class="performance-band" style="background-color: {COLORS[desc]}; opacity: 0.8;">
                {desc}: {range_text}
            </div>
            """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
