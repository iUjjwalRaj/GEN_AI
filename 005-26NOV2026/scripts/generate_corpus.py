"""Reproducible synthetic PDF corpus generator for Apex Manufacturing Industries.

Generates 5 multi-page industrial SOP, troubleshooting, safety, quality, and PLC
manuals in data/corpus_pdfs/ using PyMuPDF (fitz).
"""

from pathlib import Path
import fitz  # PyMuPDF


CORPUS_DIR = Path(__file__).resolve().parents[1] / "data" / "corpus_pdfs"


DOCUMENTS: list[dict] = [
    {
        "filename": "APEX-SOP-101_CNC_Spindle_Maintenance.pdf",
        "doc_id": "APEX-SOP-101",
        "title": "CNC High-Speed Spindle Preventive Maintenance SOP",
        "pages": [
            {
                "heading": "1. Scope and Spindle Operating Specifications",
                "body": (
                    "Apex Manufacturing Industries - Plant 4 Precision Machining Division.\n"
                    "Document ID: APEX-SOP-101 | Revision 4.2 | Effective Date: 2026-01-15.\n\n"
                    "This Standard Operating Procedure governs preventive maintenance for the "
                    "Apex-5000X 5-Axis CNC Machining Center equipped with a 24,000 RPM hybrid "
                    "ceramic-bearing electro-spindle (Model HSK-A63-24K).\n\n"
                    "Nominal Operating Parameters:\n"
                    "- Rated Continuous Power: 32 kW (S1 duty cycle)\n"
                    "- Maximum Spindle Speed: 24,000 RPM\n"
                    "- Bearing Lubrication: Air-oil mist injection at 0.35 mL/hr per bearing bank\n"
                    "- Chiller Coolant Supply Temperature: 20.0 C +/- 1.0 C (glycol-water 20/80 mix)\n"
                    "- Acceptable Axial & Radial Vibration (ISO 10816-3): <= 1.8 mm/s RMS\n"
                    "- Warning Vibration Threshold: 2.5 mm/s RMS (schedule bearing inspection)\n"
                    "- Critical Shutdown Vibration Threshold: 4.5 mm/s RMS (immediate spindle halt)\n"
                    "- Maximum Bearing Housing Temperature: 58 C (alarm at 55 C, trip at 62 C)."
                ),
            },
            {
                "heading": "2. Daily and Weekly Spindle Inspection Checklist",
                "body": (
                    "Daily Pre-Shift Checks (Operator Level 1):\n"
                    "1. Verify spindle chiller unit reservoir level and confirm supply temperature "
                    "is stabilized between 19.0 C and 21.0 C before executing warm-up.\n"
                    "2. Run the mandatory 12-minute spindle warm-up cycle (G97 S3000 -> S8000 -> S14000) "
                    "whenever the machine has been idle for more than 4 hours.\n"
                    "3. Inspect HSK-A63 taper nose for fretting corrosion, chips, or coolant residue.\n"
                    "4. Confirm air-oil lubrication pressure gauge reads 0.25 MPa +/- 0.02 MPa.\n\n"
                    "Weekly Preventive Checks (Maintenance Technician Level 2):\n"
                    "1. Measure toolholder drawbar clamping force using the calibrated HSK-A63 force "
                    "gauge. Minimum acceptable clamping force is 18.0 kN; nominal is 22.0 kN. "
                    "If clamping force drops below 18.0 kN, inspect Belleville spring stack for fatigue.\n"
                    "2. Record triaxial accelerometer readings at 12,000 RPM and 20,000 RPM.\n"
                    "3. Clean labyrinth air-purge seal filters and verify purge airflow at 45 L/min."
                ),
            },
            {
                "heading": "3. Diagnosing Spindle Vibration, Chatter, and Thermal Excursions",
                "body": (
                    "Symptom: Excessive spindle shaking, acoustic whine, or surface finish chatter.\n"
                    "Root Causes and Corrective Actions:\n"
                    "- Toolholder Imbalance: Verify dynamic balancing grade G2.5 at 24,000 RPM. "
                    "Asymmetric collets or worn pull studs induce 1X RPM synchronous vibration.\n"
                    "- Bearing Preload Degradation or Spalling: High-frequency vibration peaks in the "
                    "3.5 kHz to 8.0 kHz band indicate outer-race or ball spalling. Replace spindle "
                    "cartridge assembly; do not attempt field re-grinding of ceramic races.\n"
                    "- Thermal Excursion (Bearing Temp > 55 C): Check chiller flow sensor (minimum "
                    "flow 14 L/min), clean heat exchanger fins, and purge air pockets from the stator "
                    "cooling jacket. If air-oil mist injector is clogged, bearings will overheat within "
                    "8 minutes at high RPM.\n"
                    "- Before opening the spindle electrical junction box or chiller cabinet, execute "
                    "full Lockout/Tagout per APEX-SAF-309."
                ),
            },
        ],
    },
    {
        "filename": "APEX-MAN-204_Hydraulic_Press_Troubleshooting.pdf",
        "doc_id": "APEX-MAN-204",
        "title": "400-Ton Hydraulic Forming Press Maintenance & Troubleshooting Manual",
        "pages": [
            {
                "heading": "1. Hydraulic System Architecture and Fluid Specifications",
                "body": (
                    "Apex Manufacturing Industries - Heavy Stamping & Forming Bay.\n"
                    "Document ID: APEX-MAN-204 | Revision 3.0 | Equipment: Apex-HP400 Servo-Hydraulic Press.\n\n"
                    "System Specifications:\n"
                    "- Maximum Pressing Force: 400 Metric Tons (3,922 kN)\n"
                    "- Main System Operating Pressure: 24.5 MPa (245 bar); Relief Valve Setpoint: 27.0 MPa\n"
                    "- Hydraulic Fluid: ISO VG 46 Anti-Wear (AW) Mineral Hydraulic Oil\n"
                    "- Reservoir Capacity: 1,200 Liters; Optimal Oil Temperature: 40 C to 52 C\n"
                    "- High-Temperature Alarm: 60 C; Automatic Pump Trip: 68 C\n"
                    "- Return Line Filtration: 10-micron absolute (beta_10 >= 200); Pressure Line: 5-micron.\n"
                    "Fluid cleanliness must meet ISO 4406 code 17/15/12 or cleaner."
                ),
            },
            {
                "heading": "2. Pressure Drop, Slow Ram Cycle, and Cavitation Diagnostics",
                "body": (
                    "Fault Condition A: System Fails to Reach 24.5 MPa or Ram Moves Sluggishly.\n"
                    "1. Inspect proportional relief valve (PRV-01) for stuck pilot spool caused by "
                    "varnish or particulate contamination. Disassemble and ultrasonically clean spool.\n"
                    "2. Check variable displacement axial piston pump (PMP-MAIN) case drain flow. "
                    "Normal case drain flow at 24.5 MPa is <= 3.5 L/min. Case drain exceeding 8.0 L/min "
                    "indicates severe internal wear of slipper pads or valve plate.\n"
                    "3. Verify pre-fill valve (PFV-02) closes completely during the high-pressure "
                    "forming stroke; a leaking pre-fill seal bleeds high-pressure oil back to the tank.\n\n"
                    "Fault Condition B: Pump Cavitation (Rattling Noise, Aeration, Foaming Oil).\n"
                    "1. Check suction strainer differential pressure; vacuum must not exceed -0.02 MPa.\n"
                    "2. Inspect pump shaft seal and suction flange O-rings for air ingress.\n"
                    "3. Confirm reservoir oil level is above the sight-glass minimum mark (85% full)."
                ),
            },
            {
                "heading": "3. Accumulator Pre-Charge and Relief Valve Calibration",
                "body": (
                    "Nitrogen Bladder Accumulator (ACC-01 & ACC-02) Servicing:\n"
                    "- Target Nitrogen Pre-Charge Pressure: 11.0 MPa (at 20 C ambient) when hydraulic "
                    "side is completely depressurized to 0 MPa.\n"
                    "- Verify pre-charge every 90 days using a calibrated nitrogen charging rig. Never "
                    "use compressed air or oxygen—strictly dry industrial nitrogen (N2, 99.9% purity).\n\n"
                    "Proportional Relief Valve Calibration Procedure:\n"
                    "1. Block ram mechanically using certified safety die blocks and isolate electrical "
                    "controls per APEX-SAF-309.\n"
                    "2. Connect calibrated digital pressure transducer to test port TP-04.\n"
                    "3. Command 100% pressure setpoint in calibration mode and adjust PRV-01 mechanical "
                    "backup cap until cracking pressure is exactly 27.0 MPa +/- 0.2 MPa.\n"
                    "4. Lock jam nut and torque to 28 Nm."
                ),
            },
        ],
    },
    {
        "filename": "APEX-SAF-309_Lockout_Tagout_Safety_Protocol.pdf",
        "doc_id": "APEX-SAF-309",
        "title": "Hazardous Energy Control (Lockout/Tagout) & Arc Flash Safety Protocol",
        "pages": [
            {
                "heading": "1. Zero-Energy State Policy and Authorized Personnel",
                "body": (
                    "Apex Manufacturing Industries - Environmental Health & Safety (EHS).\n"
                    "Document ID: APEX-SAF-309 | Revision 5.1 | Compliance: OSHA 29 CFR 1910.147 & NFPA 70E.\n\n"
                    "Mandatory Rule: No employee shall perform servicing, maintenance, die setup, or "
                    "fault clearing on any machinery until all hazardous energy sources (electrical, "
                    "hydraulic, pneumatic, thermal, gravitational, and stored spring energy) are "
                    "isolated, locked, tagged, and verified at a Zero-Energy State.\n\n"
                    "Lockout Hardware Standards:\n"
                    "- Personal Padlocks: Red anodized body, keyed uniquely, one key per authorized worker.\n"
                    "- Group Lockout Hasps: Required whenever 2 or more technicians service the same asset.\n"
                    "- Danger Tags: Must list technician name, employee ID, date/time, and work order."
                ),
            },
            {
                "heading": "2. Six-Step LOTO Execution & Verification Sequence",
                "body": (
                    "Step 1 - Preparation: Identify all energy isolation points on the machine placard.\n"
                    "Step 2 - Shutdown: Perform normal controlled stop via HMI/PLC; never use E-Stop "
                    "alone as an energy isolation device.\n"
                    "Step 3 - Isolation: Open main electrical disconnect (480V 3-phase), close pneumatic "
                    "dump valve, and bleed hydraulic accumulators to 0 MPa.\n"
                    "Step 4 - Lock & Tag: Apply personal red padlock and completed Danger Tag to each "
                    "isolating device.\n"
                    "Step 5 - Stored Energy Release: Install mechanical die blocks under hydraulic rams, "
                    "discharge DC bus capacitors (wait minimum 5 minutes after VFD power-off, verify "
                    "< 50 VDC), and block suspended loads.\n"
                    "Step 6 - Verification (Try-Out): Attempt to start the machine via local controls AND "
                    "verify 0 VAC phase-to-phase and phase-to-ground using a CAT IV 600V multimeter "
                    "(Live-Dead-Live test method)."
                ),
            },
            {
                "heading": "3. Arc Flash PPE Boundaries and Emergency Override",
                "body": (
                    "Arc Flash Personal Protective Equipment (480V Panels):\n"
                    "- Incident Energy >= 8 cal/cm2 (Category 2/3): Flame-resistant (FR) arc-rated "
                    "coverall (min 12 cal/cm2), arc-rated face shield with balaclava, Class 00 "
                    "voltage-rated rubber insulating gloves with leather protectors, and safety glasses.\n"
                    "- Restricted Approach Boundary for 480V panels: 0.30 meters (12 inches).\n\n"
                    "Emergency Lock Removal Protocol:\n"
                    "Only the Plant Safety Manager and Maintenance Supervisor jointly may authorize "
                    "cutting an abandoned lock after: (1) verifying the technician is off-site, "
                    "(2) documenting three contact attempts, and (3) inspecting the machine for safe "
                    "re-energization. Notify the technician before their next shift."
                ),
            },
        ],
    },
    {
        "filename": "APEX-QLT-412_Robotic_Welding_Quality_Control.pdf",
        "doc_id": "APEX-QLT-412",
        "title": "Robotic MIG/GMAW Welding Cell Quality Control & Defect Remediation",
        "pages": [
            {
                "heading": "1. Robotic Welding Cell Process Parameters",
                "body": (
                    "Apex Manufacturing Industries - Automated Assembly & Joining Line 2.\n"
                    "Document ID: APEX-QLT-412 | Revision 2.4 | Standard: AWS D1.1 / ISO 5817 Level B.\n\n"
                    "Cell Equipment: 6-Axis Welding Robot (Apex-WeldBot R200) with 450A Synergic "
                    "Pulse GMAW Power Source.\n\n"
                    "Baseline Weld Schedule (4.0 mm Mild Steel Structural Bracket, ER70S-6 1.2 mm wire):\n"
                    "- Arc Voltage: 23.5 V +/- 0.8 V\n"
                    "- Wire Feed Speed (WFS): 8.2 m/min (Current: ~215 A)\n"
                    "- Travel Speed: 55 cm/min\n"
                    "- Contact Tip-to-Work Distance (CTWD): 15 mm +/- 2 mm\n"
                    "- Shielding Gas: 82% Argon / 18% CO2 blend at 18 L/min (38 CFH) flow rate\n"
                    "- Torch Push Angle: 10 to 15 degrees."
                ),
            },
            {
                "heading": "2. Weld Defect Troubleshooting: Porosity, Spatter, and Undercut",
                "body": (
                    "Defect 1: Surface and Subsurface Porosity (Gas Pockets).\n"
                    "- Cause: Insufficient shielding gas coverage (< 14 L/min), clogged gas diffuser, "
                    "excessive draft (> 1.5 m/s crosswind), or oil/mill-scale contamination on base metal.\n"
                    "- Action: Measure gas flow directly at the torch nozzle using a rotameter flow "
                    "checker (not just the cylinder regulator). Clean spatter from nozzle and replace "
                    "O-rings on swan-neck liner.\n\n"
                    "Defect 2: Excessive Weld Spatter & Unstable Arc.\n"
                    "- Cause: Worn contact tip (elliptical bore > 1.45 mm for 1.2 mm wire), incorrect "
                    "inductance setting, or erratic wire feed liner resistance.\n"
                    "- Action: Replace copper-chromium-zirconium (CuCrZr) contact tip every 400 arc-on "
                    "minutes. Check drive roll tension and blow out Teflon/steel wire liner.\n\n"
                    "Defect 3: Weld Undercut or Burn-Through.\n"
                    "- Cause: Arc voltage too high (> 25.5 V) or travel speed too slow (< 45 cm/min)."
                ),
            },
            {
                "heading": "3. Non-Destructive Testing (NDT) and First-Article Inspection",
                "body": (
                    "Quality Inspection Cadence:\n"
                    "- First-Article Inspection (FAI): Mandatory at start of each shift and after any "
                    "wire spool change or torch collision recovery.\n"
                    "- Visual Testing (VT): 100% of welds inspected for uniform bead profile, zero "
                    "cracks, zero surface porosity, and leg size tolerance (+1.5 mm / -0.0 mm).\n"
                    "- Ultrasonic Testing (UT) / Macro-Etch Destructive Coupon: Performed every 250 "
                    "assemblies on critical load-bearing chassis welds. Minimum penetration depth is "
                    "1.2 mm into root corner.\n"
                    "- Any weld lot failing UT penetration or exhibiting > 2% porosity area must be "
                    "quarantined in the Red Hold Cage and logged in QMS under NCR-412."
                ),
            },
        ],
    },
    {
        "filename": "APEX-PLC-505_Conveyor_VFD_Fault_Codes.pdf",
        "doc_id": "APEX-PLC-505",
        "title": "Main Assembly Conveyor VFD Fault Codes & Drive Diagnostics",
        "pages": [
            {
                "heading": "1. Conveyor Drive System Overview",
                "body": (
                    "Apex Manufacturing Industries - Final Assembly Material Handling.\n"
                    "Document ID: APEX-PLC-505 | Revision 3.3 | Drive Series: ApexDrive-VFD 750 (15 kW).\n\n"
                    "The main overhead pallet conveyor is driven by three synchronized 15 kW AC induction "
                    "motors controlled by ApexDrive-VFD 750 Variable Frequency Drives networked over "
                    "EtherNet/IP to the Plant Line PLC.\n\n"
                    "Normal Electrical & Mechanical Telemetry:\n"
                    "- Input Line Voltage: 480 VAC 3-Phase, 60 Hz\n"
                    "- DC Bus Nominal Voltage: 650 VDC (Overvoltage trip: 820 VDC; Undervoltage: 400 VDC)\n"
                    "- Rated Motor Full Load Amps (FLA): 21.0 A per drive\n"
                    "- Conveyor Chain/Belt Tension: 18 mm deflection at 100 N midpoint load\n"
                    "- Gearbox Oil Level: ISO VG 220 synthetic gear oil, checked at sight glass."
                ),
            },
            {
                "heading": "2. VFD Fault Code Reference Table (E01 - E08)",
                "body": (
                    "Fault E01 - Instantaneous Overcurrent (OC-1, > 200% FLA):\n"
                    "- Meaning: Output current exceeded 42 A during acceleration or steady run.\n"
                    "- Causes: Mechanical conveyor jam, seized gearbox bearing, or phase-to-phase motor "
                    "winding short. Action: Disconnect motor leads and megger test windings (> 100 MOhm "
                    "at 500 VDC). Inspect chain sprockets for jammed pallets.\n\n"
                    "Fault E02 - DC Bus Overvoltage (OV-2, > 820 VDC):\n"
                    "- Meaning: Regenerative energy during rapid deceleration raised DC bus above limit.\n"
                    "- Causes: Deceleration ramp too fast (< 2.0 s) or open dynamic braking resistor.\n"
                    "- Action: Increase deceleration time parameter P104 to 4.5 s and check braking "
                    "resistor resistance (should measure 22 Ohms +/- 5%).\n\n"
                    "Fault E05 - Motor Thermal Overload (OL-5, I2t Trip):\n"
                    "- Meaning: Sustained current > 115% FLA (24.2 A) for > 60 seconds.\n"
                    "- Causes: Excessive belt tension, failed motor cooling fan, or low-speed torque boost "
                    "set too high.\n\n"
                    "Fault E08 - EtherNet/IP Communication Loss (COM-8):\n"
                    "- Meaning: PLC heartbeat timeout (> 500 ms). Check M12 shielded Ethernet patch "
                    "cable and managed switch port link LED."
                ),
            },
            {
                "heading": "3. Safe Drive Reset, Parameter Backup, and Belt Tensioning",
                "body": (
                    "VFD Fault Reset Procedure:\n"
                    "1. Record active fault code and freeze-frame current/DC bus values from HMI.\n"
                    "2. Before inspecting motor terminals or opening drive cabinet, follow APEX-SAF-309 "
                    "and wait 5 full minutes for DC bus capacitors to discharge below 50 VDC.\n"
                    "3. Clear mechanical obstruction, then press RESET on HMI or toggle digital input DI-4.\n"
                    "4. Never press RESET more than twice for an E01 Overcurrent fault without megger "
                    "testing the motor—repeated resets can destroy IGBT power modules.\n\n"
                    "Conveyor Belt/Chain Tensioning:\n"
                    "- Adjust take-up screw evenly on both sides until midpoint deflection is 18 mm at "
                    "100 N force. Misaligned take-up causes edge tracking wear and elevated motor amps."
                ),
            },
        ],
    },
]


def generate_all_pdfs(output_dir: Path = CORPUS_DIR) -> list[Path]:
    """Generate all Apex Manufacturing PDFs reproducibly."""
    output_dir.mkdir(parents=True, exist_ok=True)
    generated_paths: list[Path] = []

    for doc_spec in DOCUMENTS:
        pdf_path = output_dir / doc_spec["filename"]
        doc = fitz.open()
        doc.set_metadata(
            {
                "title": doc_spec["title"],
                "author": "Apex Manufacturing Industries - Technical Documentation",
                "subject": doc_spec["doc_id"],
            }
        )

        total_pages = len(doc_spec["pages"])
        for idx, page_spec in enumerate(doc_spec["pages"], start=1):
            page = doc.new_page(width=612, height=792)  # US Letter
            # Header bar
            page.insert_text(
                (50, 48),
                f"APEX MANUFACTURING INDUSTRIES  |  {doc_spec['doc_id']}",
                fontsize=9,
                fontname="helv",
                color=(0.35, 0.4, 0.48),
            )
            page.draw_line((50, 56), (562, 56), color=(0.75, 0.78, 0.82), width=0.8)

            # Document title on page 1
            y_cursor = 82
            if idx == 1:
                page.insert_text(
                    (50, y_cursor),
                    doc_spec["title"],
                    fontsize=15,
                    fontname="helv",
                    color=(0.08, 0.14, 0.24),
                )
                y_cursor += 30

            # Section heading
            page.insert_text(
                (50, y_cursor),
                page_spec["heading"],
                fontsize=12,
                fontname="helv",
                color=(0.1, 0.28, 0.52),
            )
            y_cursor += 22

            # Body text box
            body_rect = fitz.Rect(50, y_cursor, 562, 730)
            page.insert_textbox(
                body_rect,
                page_spec["body"],
                fontsize=10.5,
                fontname="helv",
                lineheight=1.35,
                color=(0.12, 0.14, 0.18),
            )

            # Footer
            page.draw_line((50, 745), (562, 745), color=(0.75, 0.78, 0.82), width=0.5)
            page.insert_text(
                (50, 762),
                f"{doc_spec['filename']}   |   Page {idx} of {total_pages}",
                fontsize=8.5,
                fontname="helv",
                color=(0.4, 0.45, 0.5),
            )

        doc.save(pdf_path)
        doc.close()
        generated_paths.append(pdf_path)

    return generated_paths


if __name__ == "__main__":
    paths = generate_all_pdfs()
    for p in paths:
        print(f"Generated: {p}")
