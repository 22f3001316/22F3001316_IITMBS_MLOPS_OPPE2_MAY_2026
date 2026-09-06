wrk.method = "POST"
wrk.headers["Content-Type"] = "application/json"

wrk.body = [[
{
  "age": 55,
  "gender": 1,
  "cp": 2,
  "trestbps": 130,
  "chol": 250,
  "fbs": 0,
  "restecg": 1,
  "thalach": 150,
  "exang": 0,
  "oldpeak": 1.0,
  "slope": 2,
  "ca": 0,
  "thal": 2
}
]]
