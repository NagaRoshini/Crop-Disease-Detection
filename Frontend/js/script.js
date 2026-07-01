// handle weather form submit -> POST to /predict
document.addEventListener("DOMContentLoaded", () => {
  const weatherForm = document.getElementById("weatherForm");
  if (weatherForm) {
    weatherForm.addEventListener("submit", async (e) => {
      e.preventDefault();

      const Crop = document.getElementById("crop").value;
      const Temperature = parseFloat(document.getElementById("temperature").value);
      const Humidity = parseFloat(document.getElementById("humidity").value);
      const Rainfall = parseFloat(document.getElementById("rainfall").value);

      try {
        const res = await fetch("http://127.0.0.1:5000/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ Crop, Temperature, Humidity, Rainfall }),
        });

        if (!res.ok) {
          const err = await res.json();
          alert("Prediction error: " + (err.error || "Unknown error"));
          return;
        }

        const data = await res.json();
        console.log("Backend response:", data); // ✅ For debugging

        // Save full result to localStorage to be read by result page
        localStorage.setItem("prediction_result", JSON.stringify(data));
        window.location.href = "disease_result.html";
      } catch (err) {
        console.error(err);
        alert("Server error. Make sure backend (app.py) is running.");
      }
    });
  }

  // On result page, display stored prediction
  if (document.getElementById("predictedDisease")) {
    const raw = localStorage.getItem("prediction_result");
    if (raw) {
      const obj = JSON.parse(raw);
      document.getElementById("predictedDisease").innerText =
        `Predicted Disease: ${obj.predicted_disease || "N/A"}`;
      document.getElementById("advice").innerText =
        obj.advice
          ? `Advice: ${obj.advice}`
          : "Advice not available for this disease.";
    } else {
      document.getElementById("predictedDisease").innerText = "No prediction found.";
      document.getElementById("advice").innerText = "Please make a new prediction.";
    }
  }
});
