from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import httpx
import os
import pandas as pd
import importlib

from genomic_risk_pipeline import (
    load_clinvar_variant_summary, load_gwas, load_pharmgkb,
    label_risk, get_matched_diseases, integrate_nutrition_plan
)

# -----------------------------
# In-memory chat session store
# -----------------------------
chat_sessions = {}
session_counter = 0


def get_authenticated_user_id(request):
    """Simple user authentication - replace with real auth in production"""
    return "default_user"


def create_session(user_id, title=None):
    """Create a new chat session"""
    global session_counter
    session_counter += 1
    session_id = f"session_{session_counter}"

    chat_sessions[session_id] = {
        'id': session_id,
        'user_id': user_id,
        'title': title or f"Chat {session_counter}",
        'messages': []
    }
    return session_id


def get_user_sessions(user_id):
    """Get all sessions for a user"""
    return [session for session in chat_sessions.values() if session['user_id'] == user_id]


def get_session_messages(session_id):
    """Get messages from a session"""
    if session_id in chat_sessions:
        return chat_sessions[session_id]['messages']
    return []


def add_message_to_session(session_id, user_message, bot_response):
    """Add a message to a session"""
    if session_id in chat_sessions:
        chat_sessions[session_id]['messages'].append({
            'user': user_message,
            'bot': bot_response
        })


def verify_session_ownership(session_id, user_id):
    """Verify that a user owns a session"""
    return session_id in chat_sessions and chat_sessions[session_id]['user_id'] == user_id


def update_session_title(session_id, title):
    """Update session title"""
    if session_id in chat_sessions:
        chat_sessions[session_id]['title'] = title
        return True
    return False


def delete_session(session_id):
    """Delete a session"""
    if session_id in chat_sessions:
        del chat_sessions[session_id]
        return True
    return False


UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__, template_folder='templates')
CORS(app)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# -----------------------------
# Load reference SNP databases
# -----------------------------
try:
    print("🔄 Loading reference databases...")
    CLINVAR_DF = load_clinvar_variant_summary('variant_summary.txt.gz')
    GWAS_DF = load_gwas('gwas.tsv')
    PHARM_DF = load_pharmgkb('clinical_annotations.tsv')

    # Combine SNPs from all sources
    TARGET_SNPS = pd.Series(
        CLINVAR_DF.get('RS# (dbSNP)', pd.Series([], dtype=str)).tolist()
        + GWAS_DF.get('SNPS', pd.Series([], dtype=str)).tolist()
        + PHARM_DF.get('Variant', pd.Series([], dtype=str)).tolist()
    ).astype(str).str.strip().str.lower().unique()

    print(f"✅ Loaded {len(TARGET_SNPS)} target SNPs from databases")
except Exception as e:
    print(f"⚠️ Warning: Could not load reference databases: {e}")
    TARGET_SNPS = []
    CLINVAR_DF = pd.DataFrame()
    GWAS_DF = pd.DataFrame()
    PHARM_DF = pd.DataFrame()
    print("✅ Continuing with empty reference data")

# -----------------------------
# Routes
# -----------------------------
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    if 'genomicFile' not in request.files:
        return jsonify({"error": "No file part"}), 400

    file = request.files['genomicFile']
    age = int(request.form.get('age', 30))
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400

    filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(filepath)

    try:
        # ---------- Read file ----------
        with open(filepath, 'r', errors='ignore') as f:
            lines = f.readlines()

        print(f"📄 Processing file: {file.filename}")
        print(f"📄 Total lines read: {len(lines)}")

        # ---------- Parse lines (2-col or 4-col) ----------
        data = []
        for i, raw in enumerate(lines):
            line = raw.strip()
            if (not line or line.startswith('#') or line.startswith('echo') or
                line.startswith('cat') or line.startswith('EOF') or line.startswith('<<')):
                continue

            parts = line.split()

            # skip header row if present
            if i == 0 and len(parts) >= 2 and ("rsid" in parts[0].lower() or "snp" in parts[0].lower()):
                continue

            if len(parts) >= 4:
                snp, genotype = parts[0], parts[3]     # rsid, genotype
            elif len(parts) == 2:
                snp, genotype = parts[0], parts[1]     # rsid, genotype
            else:
                print(f"⚠️ Skipping malformed line {i+1}: {line}")
                continue

            data.append([snp, genotype])

        print(f"📄 Valid data rows found: {len(data)}")
        if not data:
            return jsonify({"error": "File contains no valid data rows."}), 400

        # ---------- Build & clean DataFrame ----------
        df = pd.DataFrame(data, columns=['snp', 'genotype'])
        print(f"📊 Initial DataFrame shape: {df.shape}")

        df = df.dropna()
        df = df[(df['snp'].str.strip() != '') & (df['genotype'].str.strip() != '')]
        df['snp'] = df['snp'].astype(str).str.strip().str.lower()
        df = df[df['snp'].str.startswith('rs')]

        # remove ranges/missing and keep only A/C/G/T genotypes (1–2 chars)
        df['genotype'] = df['genotype'].astype(str).str.strip()
        df = df[~df['genotype'].str.contains('-')]
        df = df[df['genotype'].str.fullmatch(r'[ACGTacgt]{1,2}')]

        # unique by SNP
        before = len(df)
        df = df.drop_duplicates(subset=['snp'], keep='first')
        print(f"📊 After cleaning & dedup: {df.shape} (removed {before - len(df)} dups)")

        if df.empty:
            return jsonify({"error": "No valid SNP data found after cleaning."}), 400

        # ---------- Pivot to wide ----------
        try:
            geno_df = df.set_index('snp').T
            print(f"✅ Pivot successful, resulting shape: {geno_df.shape}")
        except ValueError as e:
            # Extremely defensive (shouldn't hit with dedup above)
            print(f"❌ Pivot failed: {e}. Retrying with forced dedup…")
            df = df.drop_duplicates(subset=['snp'], keep='first').reset_index(drop=True)
            geno_df = df.set_index('snp').T
            print(f"✅ Pivot successful after fix, shape: {geno_df.shape}")

        # ---------- Keep only relevant SNPs ----------
        if len(TARGET_SNPS) > 0:
            valid_snps = [s for s in TARGET_SNPS if s in geno_df.columns]
            print(f"🎯 Found {len(valid_snps)} SNPs in target database")
        else:
            valid_snps = list(geno_df.columns)
            print(f"🎯 Using all {len(valid_snps)} SNPs (no target database)")

        if not valid_snps:
            # Graceful no-risk path: no overlap with target databases
            print("🎯 No matching target SNPs; proceeding with no-risk default")
            matched_snps = []
            diseases = [("Genetic variant of unknown significance", 0)]
            risk = "Low"

            return jsonify({
                "risk_level": risk,
                "matched_diseases": diseases
            })

        geno_df = geno_df[valid_snps]
        print(f"✅ SNP filtering completed, final shape: {geno_df.shape}")

        # ---------- Label risk (dedupe RSIDs to avoid pandas alignment error) ----------
        if len(CLINVAR_DF) > 0 and 'RS# (dbSNP)' in CLINVAR_DF.columns:
            clinvar_rsids = (
                CLINVAR_DF['RS# (dbSNP)']
                .astype(str).str.strip().str.lower()
                .drop_duplicates()
                .tolist()
            )
            geno_labeled, matched_snps = label_risk(geno_df.copy(), clinvar_rsids)
        else:
            geno_labeled, matched_snps = label_risk(geno_df.copy(), valid_snps)

        # ---------- Train model & predict (safe lazy import) ----------
        import genomic_risk_pipeline as grp
        print(">>> using genomic_risk_pipeline at:", getattr(grp, "__file__", "<?>"),
              "| has train_rf:", hasattr(grp, "train_rf"))

        train_rf_fn = getattr(grp, "train_rf", None)
        if train_rf_fn is None:
            grp = importlib.reload(grp)
            train_rf_fn = getattr(grp, "train_rf", None)

        def _fallback_train_rf(_df):
            print("⚠️ train_rf not available; using rule-based fallback.")
            return None, None

        train_rf_fn = train_rf_fn or _fallback_train_rf

        model, X_test = train_rf_fn(geno_labeled)
        if model is not None and X_test is not None and len(X_test) > 0:
            risk = model.predict(X_test)[0]
            print(f"✅ Model prediction: {risk}")
        else:
            total_snps = len(matched_snps)
            risk = "High" if total_snps >= 10 else ("Medium" if total_snps >= 5 else "Low")
            print(f"⚠️ Using rule-based risk: {risk} (matched SNPs: {total_snps})")

        # ---------- Disease matching ----------
        if len(CLINVAR_DF) > 0:
            diseases = get_matched_diseases(CLINVAR_DF, matched_snps)
        else:
            diseases = [("General genetic analysis", len(matched_snps))]
        print(f"✅ Disease matching completed: {len(diseases)} conditions")

        # ---------- Normalize overall risk to match nutrition plan thresholds ----------
        total_snps_for_overall = sum(count for _, count in diseases)
        if total_snps_for_overall >= 10:
            overall_risk = "High"
        elif total_snps_for_overall >= 5:
            overall_risk = "Medium"
        else:
            overall_risk = "Low"

        # Prefer consistent overall risk derived from disease counts
        risk = overall_risk

        return jsonify({
            "risk_level": risk,
            "matched_diseases": diseases
        })

    except Exception as e:
        print(f"Processing error: {str(e)}")
        return jsonify({"error": f"Processing failed: {str(e)}"}), 500
    finally:
        # Clean up uploaded file
        try:
            os.remove(filepath)
        except Exception:
            pass


def process_genome_data(genome_data):
    """Process genome data from JSON payload (same cleaning as /predict)"""
    if not genome_data:
        return []

    df = pd.DataFrame(list(genome_data.items()), columns=['snp', 'genotype'])

    df = df.dropna()
    df = df[(df['snp'].str.strip() != '') & (df['genotype'].str.strip() != '')]
    df['snp'] = df['snp'].astype(str).str.strip().str.lower()
    df = df[df['snp'].str.startswith('rs')]
    df['genotype'] = df['genotype'].astype(str).str.strip()
    df = df[~df['genotype'].str.contains('-')]
    df = df[df['genotype'].str.fullmatch(r'[ACGTacgt]{1,2}')]
    df = df.drop_duplicates(subset=['snp'], keep='first')

    if df.empty:
        return []

    geno_df = df.set_index('snp').T

    if len(TARGET_SNPS) > 0:
        valid_snps = [s for s in TARGET_SNPS if s in geno_df.columns]
    else:
        valid_snps = list(geno_df.columns)

    if not valid_snps:
        return []

    geno_df = geno_df[valid_snps]

    if len(CLINVAR_DF) > 0 and 'RS# (dbSNP)' in CLINVAR_DF.columns:
        _, matched_snps = label_risk(
            geno_df.copy(),
            CLINVAR_DF['RS# (dbSNP)'].astype(str).str.strip().str.lower().drop_duplicates().tolist()
        )
    else:
        _, matched_snps = label_risk(geno_df.copy(), valid_snps)

    return matched_snps


@app.route('/analyze_genome', methods=['POST'])
def analyze_genome():
    data = request.json
    patient_age = data.get('age', 30)

    if 'disease_results' in data:
        disease_results = data['disease_results']
    else:
        if 'genome_data' in data:
            matched_snps = process_genome_data(data.get('genome_data', {}))
            if len(CLINVAR_DF) > 0:
                disease_results = get_matched_diseases(CLINVAR_DF, matched_snps)
            else:
                disease_results = [("General genetic analysis", len(matched_snps))]
        else:
            return jsonify({"error": "Either disease_results or genome_data must be provided"}), 400

    nutrition_plans = integrate_nutrition_plan(disease_results, patient_age)

    return jsonify({
        'disease_risks': disease_results,
        'nutrition_plans': nutrition_plans
    })


# -----------------------------
# Chat APIs (unchanged)
# -----------------------------
# WARNING: Keep your API key in a .env file, not in version control!
# Use: GROQ_API_KEY = os.getenv('GROQ_API_KEY', '')
GROQ_API_KEY = os.getenv('GROQ_API_KEY', '')
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"


@app.route('/chat/sessions', methods=['GET'])
def get_sessions():
    user_id = get_authenticated_user_id(request)
    if not user_id:
        return jsonify({"error": "Authentication required"}), 401
    sessions = get_user_sessions(user_id)
    return jsonify(sessions)


@app.route('/chat/sessions', methods=['POST'])
def create_new_session():
    user_id = get_authenticated_user_id(request)
    if not user_id:
        return jsonify({"error": "Authentication required"}), 401
    data = request.json or {}
    title = data.get('title')

    session_id = create_session(user_id, title)
    return jsonify({"session_id": session_id})


@app.route('/chat/sessions/<session_id>', methods=['GET'])
def get_session_data(session_id):
    user_id = get_authenticated_user_id(request)

    if not user_id:
        return jsonify({"error": "Authentication required"}), 401

    if not verify_session_ownership(session_id, user_id):
        return jsonify({"error": "Unauthorized access to this session"}), 403

    messages = get_session_messages(session_id)
    return jsonify(messages)


@app.route('/chat/sessions/<session_id>', methods=['PUT'])
def update_session(session_id):
    user_id = get_authenticated_user_id(request)

    if not user_id:
        return jsonify({"error": "Authentication required"}), 401

    if not verify_session_ownership(session_id, user_id):
        return jsonify({"error": "Unauthorized access to this session"}), 403

    data = request.json
    if not data or 'title' not in data:
        return jsonify({"error": "Missing title parameter"}), 400

    success = update_session_title(session_id, data['title'])
    if success:
        return jsonify({"status": "success"})
    return jsonify({"error": "Session not found"}), 404


@app.route('/chat/sessions/<session_id>', methods=['DELETE'])
def delete_chat_session(session_id):
    user_id = get_authenticated_user_id(request)

    if not user_id:
        return jsonify({"error": "Authentication required"}), 401

    if not verify_session_ownership(session_id, user_id):
        return jsonify({"error": "Unauthorized access to this session"}), 403

    success = delete_session(session_id)
    if success:
        return jsonify({"status": "success"})
    return jsonify({"error": "Session not found"}), 404


@app.route('/chat', methods=['POST'])
def chat_with_ai():
    data = request.json
    if not data or 'message' not in data:
        return jsonify({"error": "Missing message parameter"}), 400

    user_message = data['message']
    session_id = data.get('session_id')

    user_id = get_authenticated_user_id(request)
    if not user_id:
        return jsonify({"error": "Authentication required"}), 401

    if not session_id:
        session_id = create_session(user_id)

    system_prompt = (
        "You are a helpful and professional AI assistant with deep expertise in medical and healthcare topics only. "
        "You must only respond to queries strictly related to medical symptoms, treatments, diseases, health advice, and similar healthcare topics. "
        "If the query is not related to medical or healthcare domains, respond only with this message:\n\n"
        "'This chatbot is only answerable to medical and healthcare queries, for other queries search it on Google.'"
        "If there is some query like hi,hey, good morning, good evening, hello, etc. the response should be:\n\n"
        "'Hello! How can I assist you with your medical or healthcare-related questions today?'"
        "If there is some query like bye, good night, take care, etc. the response should be:\n\n"
        "'Goodbye! Take care and stay healthy!'"
        "If there is some query like thank you, thanks, etc. the response should be:\n\n"
        "'You're welcome! If you have any more questions, feel free to ask.'"
        "If there is some query like what is your name, who are you, etc. the response should be:\n\n"
        "'I am a medical AI assistant here to help you with your healthcare-related questions.'"
        "If there is some query like what is your age, how old are you, etc. the response should be:\n\n"
        "'I don't have an age like humans do, but I'm here to provide you with the latest medical information.'"
        "If there is some query like some NSWF content, adult content, etc. the response should be:\n\n"
        "'I'm sorry, but I cannot assist with that. My focus is on providing medical and healthcare information.'"
        "If there is some query like some illegal content, hacking, etc. the response should be:\n\n"
        "'I'm sorry, but I cannot assist with that. My focus is on providing medical and healthcare information.'"
        "If there is some query like some political content, etc. the response should be:\n\n"
        "'I'm sorry, but I cannot assist with that. My focus is on providing medical and healthcare information.'"
        "If there is some query like some religious content, etc. the response should be:\n\n"
        "'I'm sorry, but I cannot assist with that. My focus is on providing medical and healthcare information.'"
        "If there is some query like some personal content, etc. the response should be:\n\n"
        "'I'm sorry, but I cannot assist with that. My focus is on providing medical and healthcare information.'"
        "If there is some query like asking real name, address, phone number, etc. the response should be:\n\n"
        "'I'm sorry, but I cannot assist with that. My focus is on providing medical and healthcare information.'"
    )

    # Build message history
    messages = [{"role": "system", "content": system_prompt}]

    for msg in get_session_messages(session_id):
        messages.append({"role": "user", "content": msg["user"]})
        messages.append({"role": "assistant", "content": msg["bot"]})

    messages.append({"role": "user", "content": user_message})

    try:
        headers = {
            "Authorization": f"Bearer {GROQ_API_KEY}",
            "Content-Type": "application/json",
        }

        body = {
            "model": "llama3-8b-8192",
            "messages": messages,
        }

        with httpx.Client() as client:
            response = client.post(GROQ_URL, headers=headers, json=body)
            response.raise_for_status()
            ai_response = response.json()["choices"][0]["message"]["content"]

        add_message_to_session(session_id, user_message, ai_response)

        return jsonify({
            "reply": ai_response,
            "session_id": session_id
        })

    except Exception as e:
        print(f"Error calling Groq API: {e}")
        return jsonify({"error": f"Failed to get response from AI service: {str(e)}"}), 500


@app.route('/chat/history', methods=['GET'])
def get_chat_history():
    return jsonify(list(chat_sessions.values()))


@app.route('/chat/clear', methods=['POST'])
def clear_chat_history():
    user_id = get_authenticated_user_id(request)

    if not user_id:
        return jsonify({"error": "Authentication required"}), 401

    sessions = get_user_sessions(user_id)
    for session in sessions:
        delete_session(session['id'])

    return jsonify({"message": "Chat history cleared successfully"})


if __name__ == '__main__':
    app.run(debug=True)
