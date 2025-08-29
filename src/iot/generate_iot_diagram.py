import matplotlib.pyplot as plt

def main():
    fig = plt.figure(figsize=(10, 6))
    ax = fig.add_subplot(111)
    ax.axis('off')

    boxes = [
        (0.1, 0.7, "Field Sensors\n(Soil moisture, Temp, Humidity, pH, Light)"),
        (0.35, 0.7, "Edge Node (Pi/MCU)\nTFLite Inference"),
        (0.6, 0.7, "LoRaWAN / MQTT\nGateway"),
        (0.85, 0.7, "Cloud\nStorage & API"),
        (0.6, 0.4, "Model Service\n(Training, MLOps)"),
        (0.35, 0.4, "Farmer App\n(Dashboards, Alerts)"),
        (0.1, 0.4, "Actuators\n(Irrigation, Fertilizer)"),
    ]

    for x,y,text in boxes:
        ax.annotate(text, xy=(x, y), xytext=(x, y),
                    bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="black"),
                    ha='center', va='center')

    # arrows rightwards along top row
    ax.annotate("", xy=(0.30, 0.7), xytext=(0.18, 0.7), arrowprops=dict(arrowstyle="->"))
    ax.annotate("", xy=(0.55, 0.7), xytext=(0.43, 0.7), arrowprops=dict(arrowstyle="->"))
    ax.annotate("", xy=(0.80, 0.7), xytext=(0.68, 0.7), arrowprops=dict(arrowstyle="->"))
    # cloud to model service
    ax.annotate("", xy=(0.60, 0.48), xytext=(0.85, 0.62), arrowprops=dict(arrowstyle="->"))
    # model to edge (deployment)
    ax.annotate("", xy=(0.40, 0.65), xytext=(0.60, 0.48), arrowprops=dict(arrowstyle="->"))
    # edge to actuators
    ax.annotate("", xy=(0.18, 0.4), xytext=(0.33, 0.68), arrowprops=dict(arrowstyle="->"))
    # farmer app both ways with cloud
    ax.annotate("", xy=(0.50, 0.4), xytext=(0.80, 0.7), arrowprops=dict(arrowstyle="->"))
    ax.annotate("", xy=(0.80, 0.68), xytext=(0.50, 0.42), arrowprops=dict(arrowstyle="->"))

    fig.suptitle("Smart Agriculture — AI + IoT Data Flow", y=0.95)
    plt.tight_layout()
    out = "../diagrams/iot_smart_agri_flow.png"
    plt.savefig(out, dpi=160)
    print("Saved", out)

if __name__ == "__main__":
    main()
