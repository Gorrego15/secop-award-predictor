import pandas as pd
import numpy as np
import logging
import re
from unicodedata import normalize
from difflib import get_close_matches
from sklearn.model_selection import train_test_split

# Configure logging for professional terminal output
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class SecopPreprocessor:
    def __init__(self, raw_data_path, scraped_dates_path='data/fechas.csv'):
        """Initializes the SecopPreprocessor with paths and domain dictionaries."""
        self.raw_data_path = raw_data_path
        self.scraped_dates_path = scraped_dates_path
        self.df = None
        
        # 1. Feature Selection: Exact columns needed initially
        self.initial_columns = [
            'Nivel Entidad', 'Orden Entidad', 'Nombre Entidad', 
            'Estado del Proceso', 'Objeto a Contratar', 'Detalle del Objeto a Contratar',
            'Plazo de Ejec del Contrato', 'Rango de Ejec del Contrato',
            'Cuantia Proceso', 'Cuantia Contrato', 'Ruta Proceso en SECOP I',
            'Departamento Entidad', 'Tipo De Contrato', 'Nombre Grupo'
        ]
        
        self.valid_statuses = ['CELEBRADO', 'LIQUIDADO', 'ADJUDICADO']
        self.valid_contract_types = ['OBRA', 'PRESTACIoN DE SERVICIOS', 'CONSULTORiA', 'CONCESIoN']

        self.civil_eng_keywords = [
            "construccion", "diseno", "remodelacion", "rehabilitacion", "mantenimiento", "fotovoltaicos",
            "ampliacion", "demolicion", "urbanizacion", "infraestructura", "supervision",
            "edificacion", "obra publica", "desarrollo urbano", "planificacion territorial", "arquitectura",
            "ingenieria estructural", "obra civil", "construccion sostenible", "obra hidraulica",
            "edificio", "puente", "carretera", "tunel", "presa", "aeropuerto", "puerto", "vialidad", 
            "pavimento", "cimentacion", "estructura metalica", "losa", "columna", "viga", "muro",
            "cimiento", "zapata", "pilote", "entramado", "cerramiento", "vias", "via",
            "concreto", "acero", "asfalto", "hormigon", "excavacion", "relleno", "compactacion", 
            "impermeabilizacion", "refuerzo", "prefabricados", "mamposteria", "ladrillo", "bloque", 
            "cemento", "grava", "arena", "agregados", "acero corrugado", "encofrado", "andamio",
            "drenaje", "alcantarillado", "acueducto", "bombeo", "tuberia", "valvula", "pozo septico", 
            "planta de tratamiento", "colector", "emisario", "interceptor", "red hidraulica", 
            "red sanitaria", "sistema pluvial", "caudal", "hidrologia", "hidraulica", "abastecimiento", 
            "potabilizacion", "desague", "sismorresistente", "geotecnico", "cimentacion profunda", 
            "pilotaje", "muro pantalla", "tablestacado", "anclaje", "inyeccion", "consolidacion", 
            "estabilizacion", "terraplen", "talud", "contencion", "refuerzo de suelos", "pavimento rigido",
            "pavimento flexible", "mezcla asfaltica", "concreto armado", "concreto pretensado", "concreto postensado"
        ]

        self.categorias_obra = {
            "vias de comunicacion": ['carretera', 'huella', 'vias?', 'tunel', 'vialidad', 'pavimento', 'asfalt', 'vial', 'calzada', 'transito', 'semaforo', 'interseccion', 'glorieta'],
            "edificaciones": ['edific(io|acion|aciones)?', 'sede', 'cocina', 'educativ', 'establecimiento', 'multifuncional', 'hogar', 'batallon', 'vivienda', 'comedor', 'estructura', 'losa', 'cerramiento', 'viga', 'entramado', 'remodelacion', 'ampliacion', 'demolicion', 'arquitectura', 'bloque', 'construccion', 'aula', 'oficina', 'local','casa','hospital'],
            "puentes": ['puente', 'viaducto', 'paso( |-)elevado', 'pasarela'],
            "obras hidraulicas": ['presa', 'tanque', 'acequia', 'hidric', 'drenaje', 'acueducto', 'alcantarillado', 'pozo( |-)septico', 'colector', 'emisario', 'interceptor', 'hidrau', 'sanitar', 'pluvial', 'caudal', 'abastecimiento', 'potabilizacion', 'desague', 'bomba( |-)agua', 'acu(educto|ifero|a)?', 'riego', 'canal', 'tuberia', 'planta( |-)tratamiento','cauce','humedal'],
            "infraestructura urbana": ['urbanizacion', 'sendero', 'publica', 'desarrollo( |-)urbano', 'planificacion( |-)territorial', 'andamio', 'supervision', 'mantenimiento', 'parque', 'plaza', 'mobiliario( |-)urbano', 'alumbrado', 'jardin', 'espacio( |-)publico','urbanismo','botadero'],
            "infraestructura energetica e industrial": ['fotovoltaico', 'energ', 'electric', 'subestacion', 'transformador', 'generador', 'solar', 'eolico', 'industr', 'fabrica', 'planta', 'maquinaria', 'equipo','electrificacion'],
            "transporte masivo": ['aeropuerto', 'puerto', 'terminal', 'transporte', 'metro', 'tren', 'bus', 'autobus', 'transmilenio'],
            "deportivas": ['cancha', 'estadio', 'piscina', 'polideportivo', 'gimnasio', 'complejo( |-)deportivo', 'coliseo', 'deportiv', 'ejercicio', 'futbol', 'baloncesto', 'tenis', 'natacion'],
            "obras geotecnicas y de estabilizacion": ['cimentacion', 'cimiento', 'zapata', 'pilote', 'geotecn', 'anclaje', 'inyeccion', 'consolidacion', 'estabilizacion', 'muro( |-)pantalla', 'tablestacado', 'talud', 'contencion', 'suelo', 'excavacion', 'terraplen', 'terreno', 'relleno', 'compactacion', 'mecanica( |-)suelo', 'geolog']
        }

        self.patrones_entidad = {
            'Alcaldia': r'alcald[ií]a|municipal|municipio|municipalidad',
            'Gobernacion': r'gobernaci[oó]n|departamental|departamento',
            'Ministerio': r'ministerio|min[aá]ster',
            'Empresas Publicas': r'empresa p[uú]blica|aguas|acueducto|alcantarillado|energ[ií]a|electricidad|servicios p[uú]blicos',
            'Salud': r'hospital|cl[ií]nica|salud|medicina|sanidad|eps|ips',
            'Educacion': r'educaci[oó]n|colegio|universidad|escuela|instituto|sena',
            'Policia': r'polic[ií]a|dnp|fiscal[ií]a|ej[eé]rcito|fuerza a[eé]rea|armada'
        }

    # --- [PRIVATE METHODS FOR NLP] ---
    def _normalize_text(self, text):
        if not isinstance(text, str): return ""
        text = normalize('NFKD', text).encode('ASCII', 'ignore').decode('ASCII')
        return text.lower()

    def _levenshtein(self, s1, s2):
        if len(s1) < len(s2): return self._levenshtein(s2, s1)
        if len(s2) == 0: return len(s1)
        previous_row = range(len(s2) + 1)
        for i, c1 in enumerate(s1):
            current_row = [i + 1]
            for j, c2 in enumerate(s2):
                insertions = previous_row[j + 1] + 1
                deletions = current_row[j] + 1
                substitutions = previous_row[j] + (c1 != c2)
                current_row.append(min(insertions, deletions, substitutions))
            previous_row = current_row
        return previous_row[-1]

    def _is_civil_engineering(self, text):
        texto_norm = self._normalize_text(text)
        for palabra in self.civil_eng_keywords:
            if re.search(r'\b' + re.escape(palabra) + r'\b', texto_norm): return "Si"
        
        palabras_texto = texto_norm.split()
        for p_texto in palabras_texto:
            for p_clave in self.civil_eng_keywords:
                if p_clave in p_texto or p_texto in p_clave:
                    if len(p_texto) > 5 and len(p_clave) > 5:
                        if self._levenshtein(p_texto, p_clave) <= 2: return "Si"
        return "No"

    def _classify_construction_type(self, text):
        if not isinstance(text, str): return "General"
        text = text.lower()
        text = re.sub(r'[^a-z0-9 ]', ' ', text)
        for categoria, patrones in self.categorias_obra.items():
            for patron in patrones:
                if re.search(r'\b' + patron + r'[a-z]*\b', text):
                    return categoria
        palabras = text.split()
        for palabra in palabras:
            for categoria, patrones in self.categorias_obra.items():
                for patron in patrones:
                    if get_close_matches(palabra, [patron], n=1, cutoff=0.7):
                        return categoria
        return "General"

    def _classify_entity_type(self, nombre_entidad):
        if not isinstance(nombre_entidad, str): return "Otros"
        nombre = nombre_entidad.lower()
        for tipo, patron in self.patrones_entidad.items():
            if re.search(patron, nombre): return tipo
        return "Otros"

    # --- [PUBLIC METHODS OF THE PIPELINE] ---
    
    def load_and_filter_base_data(self):
        """Step 1: Load and basic filtering."""
        logging.info("Step 1: Loading raw data and applying base filters...")
        try:
            self.df = pd.read_csv(self.raw_data_path, sep=';', low_memory=False, on_bad_lines='skip')
        except TypeError:
            self.df = pd.read_csv(self.raw_data_path, sep=';', low_memory=False, error_bad_lines=False, warn_bad_lines=True)
            
        self.df = self.df[self.initial_columns].copy()
        self.df = self.df[self.df['Estado del Proceso'].isin(self.valid_statuses)]
        self.df = self.df[self.df['Tipo De Contrato'].isin(self.valid_contract_types)]
        return self

    def extract_independent_features(self):
        """Step 2: Calculate target variable (%PO) and text lengths."""
        logging.info("Step 2: Calculating %PO and text lengths...")
        self.df = self.df.drop_duplicates(subset=['Ruta Proceso en SECOP I'], keep=False)
        self.df['%PO'] = self.df['Cuantia Contrato'] / self.df['Cuantia Proceso']
        self.df['Len objeto'] = self.df['Detalle del Objeto a Contratar'].astype(str).str.len()
        self.df = self.df[(self.df['Len objeto'] > 10) & (self.df['%PO'] > 0.8) & (self.df['%PO'] <= 1.0)]
        return self

    def apply_nlp_classification(self):
        """Step 3: Applies NLP logic to classify construction and entity types."""
        logging.info("Step 3: Applying NLP domain classification (Regex & Fuzzy Matching)...")
        self.df['relacionado'] = self.df['Detalle del Objeto a Contratar'].apply(self._is_civil_engineering)
        mask = (self.df['relacionado'] == 'No') & (self.df['Tipo De Contrato'] == 'OBRA')
        self.df.loc[mask, 'relacionado'] = 'Si'
        self.df = self.df[self.df['relacionado'] == 'Si']
        self.df = self.df[self.df['Nivel Entidad'] != 'No Definido']
        
        self.df['tipo_obra'] = self.df['Detalle del Objeto a Contratar'].apply(self._classify_construction_type)
        self.df['tipo_entidad'] = self.df['Nombre Entidad'].apply(self._classify_entity_type)
        self.df.drop(columns=['Len objeto', 'relacionado'], inplace=True, errors='ignore')
        return self

    def standardize_execution_time(self):
        """Step 4: Standardize execution times to days."""
        logging.info("Step 4: Standardizing execution times...")
        self.df = self.df[self.df['Rango de Ejec del Contrato'] != 'N']
        self.df['Plazo_corregido_dias'] = np.where(
            self.df['Rango de Ejec del Contrato'] == 'M',
            self.df['Plazo de Ejec del Contrato'] * 30,
            self.df['Plazo de Ejec del Contrato']
        )
        cols_to_drop = ['Plazo de Ejec del Contrato', 'Nombre Entidad', 'Objeto a Contratar', 'Detalle del Objeto a Contratar', 'Rango de Ejec del Contrato']
        self.df.drop(columns=cols_to_drop, inplace=True, errors='ignore')
        return self

    def integrate_scraped_dates_and_filter(self):
        """Step 5: Integrates external scraped dates and applies financial/time business rules."""
        logging.info("Step 5: Integrating scraped dates and applying financial filters...")
        try:
            df_dates = pd.read_csv(self.scraped_dates_path, sep=';')
            df_dates.dropna(subset=['fecha_cierre'], inplace=True)
            df_dates = df_dates.drop_duplicates(subset=['Ruta Proceso en SECOP I'])
            df_dates = df_dates[['Ruta Proceso en SECOP I', 'fecha_apertura', 'fecha_cierre']]
        except FileNotFoundError:
            logging.error(f"Could not find the scraped dates file at {self.scraped_dates_path}")
            return self
            
        self.df = self.df.merge(df_dates, on='Ruta Proceso en SECOP I', how='left')
        
        self.df['fecha_apertura_dt'] = pd.to_datetime(self.df['fecha_apertura'].astype(str).str.split().str[0], format='%d-%m-%Y', errors='coerce')
        self.df['fecha_cierre_dt'] = pd.to_datetime(self.df['fecha_cierre'].astype(str).str.split().str[0], format='%d-%m-%Y', errors='coerce')
        
        self.df['plazo_proceso'] = (self.df['fecha_cierre_dt'] - self.df['fecha_apertura_dt']).dt.days
        self.df.drop(columns=['fecha_apertura', 'fecha_cierre', 'fecha_apertura_dt', 'fecha_cierre_dt'], inplace=True, errors='ignore')
        
        self.df.loc[(self.df['plazo_proceso'] < 0) | (self.df['plazo_proceso'] > 500), 'plazo_proceso'] = 0
        
        df_valid_durations = self.df[self.df['plazo_proceso'] > 0]
        means_by_entity = df_valid_durations.groupby('tipo_entidad')['plazo_proceso'].mean().round(1)
        
        invalid_mask = self.df['plazo_proceso'].isna() | (self.df['plazo_proceso'] == 0)
        self.df.loc[invalid_mask, 'plazo_proceso'] = self.df.loc[invalid_mask, 'tipo_entidad'].map(means_by_entity)
        
        self.df = self.df[(self.df['Plazo_corregido_dias'] > 30) & (self.df['Plazo_corregido_dias'] < 1825)]
        
        # Filtro de mínima cuantía integrado
        self.df = self.df[self.df['Cuantia Contrato'] >= 100240000]
        return self

    def apply_eda_transformations_and_split(self, output_dir='data/'):
        """
        Step 6: Applies the categorical grouping (binning) and extreme outlier filtering 
        discovered during EDA, renames columns for the model, and splits the data.
        """
        logging.info("Step 6: Applying EDA transformations, grouping rare categories, and splitting data...")
        
        # 1. Rename columns for the model to match EDA expectations
        self.df.rename(columns={
            'tipo_obra': 'Tipo de Obra', 
            'Plazo_corregido_dias': 'Plazo contrato',
            'plazo_proceso': 'Plazo del proceso',
            'tipo_entidad': 'Tipo de Entidad'
        }, inplace=True)

        # 2. Filter upper extreme values (Outliers identified in EDA)
        self.df = self.df[self.df['Cuantia Contrato'] <= 100000000000]

        # 3. Categorical Binning (Grouping low-frequency categories into 'others')
        main_entities = ['Alcaldia', 'Gobernacion', 'Educacion']
        self.df['Tipo de Entidad'] = self.df['Tipo de Entidad'].apply(lambda x: x if x in main_entities else 'otros tipos de entidad')

        main_works = ['edificaciones', 'vias de comunicacion', 'infraestructura urbana', 'obras hidraulicas']
        self.df['Tipo de Obra'] = self.df['Tipo de Obra'].apply(lambda x: x if x in main_works else 'otros tipos de obra')

        # ---> ADDED: Contract Type Binning
        main_contracts = ['OBRA']
        self.df['Tipo De Contrato'] = self.df['Tipo De Contrato'].apply(lambda x: x if x in main_contracts else 'otros contratos')

        main_depts = ['CUNDINAMARCA','ANTIOQUIA','BOGOTa D.C.','BOYACa','SANTANDER','NARIÑO','CoRDOBA','META','NORTE DE SANTANDER','SUCRE','CASANARE','VALLE DEL CAUCA','ARAUCA','CESAR','BOLiVAR','CAUCA','TOLIMA','LA GUAJIRA','MAGDALENA','HUILA','ATLaNTICO','PUTUMAYO','CALDAS','CAQUETa']
        self.df['Departamento Entidad'] = self.df['Departamento Entidad'].apply(lambda x: x if x in main_depts else 'otros departamentos')

        main_orders = ['TERRITORIAL DISTRITAL MUNICIPAL NIVEL 6','TERRITORIAL DISTRITAL MUNICIPAL NIVEL 2','TERRITORIAL DEPARTAMENTAL DESCENTRALIZADO','TERRITORIAL DISTRITAL MUNICIPAL NIVEL 4','TERRITORIAL DISTRITAL MUNICIPAL NIVEL 5','TERRITORIAL DEPARTAMENTAL CENTRALIZADO','NACIONAL DESCENTRALIZADO','NACIONAL CENTRALIZADO']
        self.df['Orden Entidad'] = self.df['Orden Entidad'].apply(lambda x: x if x in main_orders else 'otros')

        main_groups = ['[F] SERVICIOS', '[G] TERRENOS, EDIFICIOS, ESTRUCTURAS Y ViAS']
        self.df['Nombre Grupo'] = self.df['Nombre Grupo'].apply(lambda x: x if x in main_groups else 'otros grupos')

        # 4. Final Cleanup: Drop columns no longer needed by the neural network
        cols_to_drop = ['Nivel Entidad', 'Ruta Proceso en SECOP I', 'Estado del Proceso']
        self.df.drop(columns=cols_to_drop, inplace=True, errors='ignore')
        
        # Scale Target Variable (%PO) to 0-100 format
        if self.df['%PO'].max() <= 1.0:
            self.df['%PO'] = self.df['%PO'] * 100

        # ---> ADDED: Undersampling exactly 100% adjudications to prevent model bias
        logging.info("Balancing dataset: Undersampling exactly 100% PO contracts to prevent model bias...")
        df_high = self.df[self.df['%PO'] == 100.0]
        
        # Safe sampling: only sample if we have more than 500 records
        if len(df_high) > 500:
            df_high = df_high.sample(n=500, random_state=42)
            
        df_rest = self.df[self.df['%PO'] < 100.0]
        
        # Update self.df with the balanced dataset and reset index
        self.df = pd.concat([df_high, df_rest]).reset_index(drop=True)

        # Save the complete processed and balanced dataset before splitting
        import os
        os.makedirs(output_dir, exist_ok=True)
        complete_path = os.path.join(output_dir, 'df_model_complete.csv')
        self.df.to_csv(complete_path, sep=';', index=False)
        logging.info(f"Complete balanced dataset saved to: {complete_path}")

        # 5. Data Splitting (70% Train, 15% Val, 15% Test)
        logging.info("Splitting dataset into Train (70%), Validation (15%), and Test (15%)...")
        df_train, df_temp = train_test_split(self.df, test_size=0.3, random_state=42)
        df_test, df_val = train_test_split(df_temp, test_size=0.5, random_state=42)

        # 6. Save the split dataframes
        train_path = os.path.join(output_dir, 'final_dataset_train.csv')
        val_path = os.path.join(output_dir, 'final_dataset_val.csv')
        test_path = os.path.join(output_dir, 'final_dataset_test.csv')
        
        df_train.to_csv(train_path, sep=';', index=False)
        df_val.to_csv(val_path, sep=';', index=False)
        df_test.to_csv(test_path, sep=';', index=False)
        
        logging.info(f"Data splits saved successfully to {output_dir}")
        
        return self.df, df_train, df_val, df_test

    def run_pipeline(self):
        """Orchestrates the entire preprocessing pipeline from raw to ML-ready splits."""
        logging.info("--- Starting SECOP I Preprocessing Pipeline ---")
        
        # Method chaining returns the tuple with our 4 dataframes from the last step
        df_complete, df_train, df_val, df_test = (
            self.load_and_filter_base_data()
            .extract_independent_features()
            .apply_nlp_classification()
            .standardize_execution_time()
            .integrate_scraped_dates_and_filter()
            .apply_eda_transformations_and_split()
        )
        
        logging.info("--- Pipeline Execution Finished Successfully ---")
        
        # Return the actual dataframes so main.py can unpack them
        return df_complete, df_train, df_val, df_test