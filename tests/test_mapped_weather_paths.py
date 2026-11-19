import unittest

import numpy as np

from runoff_response.mapped_weather_paths import replace_weather_path


class MappedWeatherPathTests(unittest.TestCase):
    def data(self):
        ds=dict(issue=np.array(["2008-02-28","2008-02-29","2008-03-01"],dtype="datetime64[D]"),
            path1=np.zeros((3,14),np.float32),path7=np.zeros((3,26),np.float32),
            input_available=np.array([[True,True],[True,False],[False,False]]),
            base=np.ones((3,2)),y=np.full((3,2),np.nan),scale=np.ones((3,2)))
        scalers={key:dict(mean=[0.]*n,std=[1.]*n) for key,n in (("path1",14),("path7",26))}
        rain=np.tile(np.arange(1.,11.),(3,1)); rain[1,4:]=np.nan;rain[2,:]=np.nan
        return ds,scalers,rain

    def test_short_prefix_and_original_inputs_are_preserved(self):
        ds,scalers,rain=self.data(); out=replace_weather_path(ds,rain,scalers,0)
        # Short summary is sum/max of positions 1..3 followed by position 4.
        np.testing.assert_allclose(out["path1"][0,:6],[6.,np.log(7.),3.,np.log(4.),4.,np.log(5.)],rtol=1e-7)
        altered=rain.copy();altered[:,4:]=99999.
        other=replace_weather_path(ds,altered,scalers,0)
        np.testing.assert_array_equal(out["path1"],other["path1"])
        np.testing.assert_array_equal(ds["path1"],np.zeros((3,14),np.float32))
        for key in ("base","y","scale","input_available","path7"):
            self.assertIs(out[key],ds[key])

    def test_endpoint_support_and_missing_active_weather(self):
        ds,scalers,rain=self.data();out=replace_weather_path(ds,rain,scalers,1)
        np.testing.assert_array_equal(out["path7"][1:],ds["path7"][1:])
        bad=rain.copy();bad[0,0]=np.nan
        with self.assertRaises(ValueError):replace_weather_path(ds,bad,scalers,0)


if __name__=="__main__":unittest.main()
